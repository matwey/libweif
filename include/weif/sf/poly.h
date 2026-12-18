/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Copyright (C) 2022-2023  Matwey V. Kornilov <matwey.kornilov@gmail.com>
 */

#ifndef _WEIF_SF_POLY_H
#define _WEIF_SF_POLY_H

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <type_traits>
#include <vector>

#include <boost/math/interpolators/cardinal_cubic_b_spline.hpp>
#include <boost/math/quadrature/exp_sinh.hpp>
#include <boost/math/special_functions/sinc.hpp>

#include <xtensor/containers/xadapt.hpp>
#include <xtensor/misc/xcomplex.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/misc/xpad.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include <weif/detail/fftw3_wrap.h> // IWYU pragma: keep
#include <weif/uniform_grid.h>
#include <weif/spectral_response.h>
#include <weif_export.h>


namespace weif {
namespace sf {

template<class T, class SplineValue>
class cardinal_cubic_b_spline_view {
public:
	using value_type = T;

private:
	const boost::math::interpolators::cardinal_cubic_b_spline<SplineValue>* spline_;
	std::size_t size_;
	SplineValue scale_;

public:
	cardinal_cubic_b_spline_view(
		const boost::math::interpolators::cardinal_cubic_b_spline<SplineValue>& spline,
		std::size_t size, SplineValue scale) noexcept:
		spline_{&spline}, size_{size}, scale_{scale} {}

	value_type operator()(value_type x) const {
		return static_cast<value_type>((*spline_)(static_cast<SplineValue>(x)) * scale_);
	}

	template<class E>
	auto operator()(const xt::xexpression<E>& e) const {
		const auto view = *this;
		return xt::make_lambda_xfunction([view] (auto x) {
			return view(x);
		}, e.derived_cast());
	}

	value_type prime(value_type x) const {
		return static_cast<value_type>(spline_->prime(static_cast<SplineValue>(x)) * scale_);
	}

	value_type double_prime(value_type x) const {
		return static_cast<value_type>(spline_->double_prime(static_cast<SplineValue>(x)) * scale_);
	}

	xt::xtensor<value_type, 1> values() const {
		xt::xtensor<value_type, 1> result{std::array{size_}};
		for (std::size_t i = 0; i < size_; ++i)
			result(i) = operator()(static_cast<value_type>(i));
		return result;
	}

	xt::xtensor<value_type, 1> double_primes() const {
		xt::xtensor<value_type, 1> result{std::array{size_}};
		for (std::size_t i = 0; i < size_; ++i)
			result(i) = static_cast<value_type>(
				spline_->double_prime(static_cast<SplineValue>(i)) * scale_);
		return result;
	}

	std::size_t size() const noexcept { return size_; }
};

/**
 * @brief Polychromatic spectral filter
 *
 * @tparam T Numeric type used for calculations
 * @ingroup api_sf
 *
 * Evaluates a polychromatic spectral filter using numerically provided spectral response data.
 * During construction, the class computes and stores the Fourier transform of the spectral response
 * for subsequent evaluations. Internally, it applies the Fourier shift theorem
 * by using the carrier wavelength as the new origin point for the spectral
 * response, ensuring smooth Fourier transform results and improved numerical
 * accuracy. The equivalent wavelength is also evaluated during this process.
 *
 * @note Before using the filter, it must be normalized. Example usage:
 * @code
 * poly spectral_filter(spectral_response, 4096);
 * const auto equiv_lambda = spectral_filter.equiv_lambda(); // store the wavelength value for later use
 * spectral_filter.normalize(); // spectral_filter is now ready for use
 * @endcode
 *
 * Reference: Tokovinin (2003) "Polychromatic scintillation", https://doi.org/10.1364/JOSAA.20.000686
 */
template<class T>
class WEIF_TEMPLATE_EXPORT poly {
public:
	using value_type = T; ///< Numeric type used for calculations

private:
	static constexpr std::size_t minimum_spline_samples = 5;
	static constexpr std::size_t minimum_fft_size = 2 * (minimum_spline_samples - 1);
	using spline_value_type = std::conditional_t<std::is_same_v<value_type, float>, double, value_type>;
	using spline_type = boost::math::interpolators::cardinal_cubic_b_spline<spline_value_type>;

	/* Consider using different type for uniform_grid, for instance, boost::cpp_dec_float */
	uniform_grid<value_type> grid_; ///< Grid for spline interpolation
	spline_type real_; ///< Real part spline
	spline_type imag_; ///< Imaginary part spline
	spline_value_type spline_scale_{1};
	value_type carrier_; ///< Carrier wavelength
	value_type equiv_lambda_; ///< Equivalent wavelength

	value_type eval_equiv_lambda() const;

	template<class E>
	xt::xtensor<std::complex<value_type>, 1> make_fft(const xt::xexpression<E>& e);

	template<class E>
	static spline_type make_spline(const xt::xexpression<E>& e, bool natural_boundary) {
		std::vector<spline_value_type> samples;
		samples.reserve(e.derived_cast().size());
		for (const auto& value: e.derived_cast())
			samples.push_back(static_cast<spline_value_type>(value));

		if (!natural_boundary)
			return {samples.begin(), samples.end(), 0, 1, 0, 0};

		const auto interior_size = samples.size() - 2;
		std::vector<spline_value_type> modified_rhs(interior_size);
		std::vector<spline_value_type> modified_upper(interior_size);
		for (std::size_t j = 0; j < interior_size; ++j) {
			const auto i = j + 1;
			const auto rhs = 6 * (samples[i + 1] - 2 * samples[i] + samples[i - 1]);
			const auto denominator = j == 0 ? 4 : 4 - modified_upper[j - 1];
			modified_upper[j] = j + 1 < interior_size ? 1 / denominator : 0;
			modified_rhs[j] = (rhs - (j == 0 ? 0 : modified_rhs[j - 1])) / denominator;
		}
		for (std::size_t j = interior_size - 1; j > 0; --j)
			modified_rhs[j - 1] -= modified_upper[j - 1] * modified_rhs[j];

		const auto left_slope = samples[1] - samples[0] - modified_rhs.front() / 6;
		const auto right_slope = samples.back() - samples[samples.size() - 2] + modified_rhs.back() / 6;
		return {samples.begin(), samples.end(), 0, 1, left_slope, right_slope};
	}

	template<class E1, class E2>
	poly(const uniform_grid<value_type>& grid, const xt::xexpression<E1>& real, const xt::xexpression<E2>& imag, value_type carrier):
		grid_{grid},
		real_{make_spline(real.derived_cast(), false)},
		imag_{make_spline(imag.derived_cast(), true)},
		carrier_{carrier},
		equiv_lambda_{eval_equiv_lambda()} {}

	template<class E>
	poly(value_type delta, const xt::xexpression<E>& e, value_type carrier):
		poly({static_cast<value_type>(0), delta, e.derived_cast().size()},
			xt::real(e.derived_cast()),
			xt::imag(e.derived_cast()),
			carrier) {}

	poly(const spectral_response<value_type>& response, std::size_t carrier_idx, std::size_t padded_size):
		poly(static_cast<value_type>(1) / response.grid().delta() / padded_size,
			make_fft(xt::view(
				xt::tile(xt::pad(response.data() / response.grid().values(),
					std::vector<std::size_t>{{0, (padded_size > response.grid().size() ? padded_size - response.grid().size() : 0)}}), {2}),
				xt::range(carrier_idx, carrier_idx + padded_size))),
			response.grid().values()[carrier_idx]) {}

public:
	/**
	 * @brief Construct from spectral response with specified carrier wavelength
	 * @param response Input spectral response
	 * @param size Interpolation grid size
	 * @param carrier Carrier wavelength
	 */
	poly(const spectral_response<value_type>& response, std::size_t size, value_type carrier):
		poly(response, response.grid().to_index(carrier), std::max({
			response.grid().size(), size,
			/* The FFT yields size / 2 + 1 spline samples; Boost needs five when estimating slopes. */
			minimum_fft_size })) {}

	/**
	 * @brief Construct from spectral response
	 * @param response Input spectral response
	 * @param size Interpolation grid size
	 */
	poly(const spectral_response<value_type>& response, std::size_t size):
		poly(response, size, response.effective_lambda()) {}

	/// @brief Returns frequency grid for the spectral response Fourier transform
	/// @return Frequency grid for the spectral response Fourier transform
	const uniform_grid<value_type>& grid() const noexcept { return grid_; }
	/// @brief Returns real part of the spectral response Fourier transform
	/// @return Real part of the spectral response Fourier transform
	auto real() const noexcept {
		return cardinal_cubic_b_spline_view<value_type, spline_value_type>{real_, grid_.size(), spline_scale_};
	}
	/// @brief Returns imaginary part of the spectral response Fourier transform
	/// @return Imaginary part of the spectral response Fourier transform
	auto imag() const noexcept {
		return cardinal_cubic_b_spline_view<value_type, spline_value_type>{imag_, grid_.size(), spline_scale_};
	}
	/// @brief Returns carrier wavelength
	/// @return Carrier wavelength
	value_type carrier() const noexcept { return carrier_; }

	/**
	 * @brief Returns equivalent wavelength
	 * @return Equivalent wavelength
	 *
	 * Equivalent wavelength is the wavelength of the monochromatic radiation producing the same scintilattion as the polychromatic filter.
	 *
	 * Reference: Kornilov V., et al. (2021) "Useful relations for the analysis of stellar scintillation at the entrance pupil of a telescope", https://doi.org/10.1364/JOSAA.420572
	 */
	value_type equiv_lambda() const noexcept { return equiv_lambda_; }

	/**
	 * @brief Call operator for polychromatic spectral filter
	 *
	 * Evaluates the filter function for a given argument.
	 *
	 * @param x Normalized squared frequency \f$x = z f^2 = \frac{u^2}{\lambda}\f$
	 * @return Filter value at x
	 */
	value_type operator() (const value_type x) const noexcept {
		using namespace std;

		const auto ax = abs(x);

		if (grid() <= ax)
			return static_cast<value_type>(0);
		if (ax == static_cast<value_type>(0))
			return static_cast<value_type>(0);

		constexpr auto PI = xt::numeric_constants<value_type>::PI;
		const auto c = PI * carrier();
		const auto cx = ax * c;
		const auto dx = (ax / static_cast<value_type>(2) - grid().origin()) / grid().delta();

		/*
		 * Implementation note
		 *
		 * Tokovinin (2003), and Kornilov and Safonov (2019) noted that
		 * the spectral filter is a squared imaginary and real parts of
		 * Fourier transform for the spectral response. Because of
		 * squaring, it does not matter which sign they used in the
		 * definition of the Fourier transform.
		 *
		 * However, when the Fourier shift theorem is applied the sign
		 * must be consistent with FFTW3 real-to-complex routines used
		 * to perform actual Fourier transform. The FFTW3 uses a minus
		 * sign for the forward Fourier transform. Note, that atmos
		 * software uses the opposite sign.
		 */

		return pow(sin(cx) * real()(dx) - cos(cx) * imag()(dx), 2);
	}

	/**
	 * @brief Evaluate regularized monochromatic spectral filter
	 *
	 * Evaluates \f$ x^2 E(x). \f$
	 *
	 * @param x Normalized squared frequency \f$x = z f^2 = \frac{u^2}{\lambda}\f$
	 * @return Regularized filter value at x
	 */
	value_type regular(const value_type x) const noexcept {
		using namespace std;
		using boost::math::sinc_pi;

		const auto ax = abs(x);

		if (grid() <= ax)
			return static_cast<value_type>(0);

		constexpr auto PI = xt::numeric_constants<value_type>::PI;
		const auto c = PI * carrier();
		const auto cx = ax * c;
		const auto dx = (ax / static_cast<value_type>(2) - grid().origin()) / grid().delta();
		const auto im = (dx < static_cast<value_type>(1) ?
			(spline_scale_ * (imag_.prime(0) + imag_.double_prime(0) * dx / static_cast<spline_value_type>(2) +
				(imag_.double_prime(1) - imag_.double_prime(0)) * dx * dx / static_cast<spline_value_type>(6))) /
				(grid().delta() * static_cast<value_type>(2)) :
			imag()(dx) / ax);

		return pow(c * sinc_pi(cx) * real()(dx) - cos(cx) * im, 2);
	}

	/**
	 * @brief Call operator for polychromatic spectral filter with tensor input
	 *
	 * Evaluates the filter function for an array of arguments.
	 *
	 * @param e Input tensor of dimensionless spatial frequency magnitudes
	 * @return Tensor of spectral filter values with same shape as input
	 */
	template<class E, xt::enable_xexpression<E, bool> = true>
	auto operator() (E&& e) const noexcept {
		return xt::make_lambda_xfunction([this] (auto x) -> decltype(x) {
			return this->operator()(x);
		}, std::forward<E>(e));
	}

	/**
	 * @brief Evaluate regularized polychromatic spectral filter for tensor input
	 *
	 * Evaluates \f$ x^2 E(x) \f$ for an array of arguments.
	 *
	 * @param e Input tensor of dimensionless spatial frequency magnitudes
	 * @return Tensor of regularized spectral filter values with same shape as input
	 */
	template<class E, xt::enable_xexpression<E, bool> = true>
	auto regular(E&& e) const noexcept {
		return xt::make_lambda_xfunction([this] (auto x) -> decltype(x) {
			return this->regular(x);
		}, std::forward<E>(e));
	}

	/**
	 * @brief Normalizes the filter in-place
	 *
	 * After normalization the internal wavelengths in filter are expressed
	 * in relative units as expected by weight function integating routines.
	 *
	 * @return Reference to modified object
	 */
	poly<value_type>& normalize();

	/**
	 * @brief Creates normalized copy of the filter
	 * @see normalize()
	 * @return New normalized filter object
	 */
	poly<value_type> normalized() const;
};

template<class T>
template<class E>
xt::xtensor<std::complex<typename poly<T>::value_type>, 1> poly<T>::make_fft(const xt::xexpression<E>& e) {
	const auto size = e.derived_cast().size();

	xt::xtensor<std::complex<value_type>, 1> ret{std::array{size / 2 + 1}};
	auto in_adapter = xt::adapt(reinterpret_cast<value_type*>(ret.data()), size, xt::no_ownership(), std::array{size});
	in_adapter.assign(e);

	detail::fft_plan_r2c plan{std::array{static_cast<int>(size)}, in_adapter.data(), ret.data(), FFTW_ESTIMATE | FFTW_DESTROY_INPUT};
	plan(in_adapter.data(), ret.data());

	/* Boundary condition at +inf */
	ret(ret.size()-1) = std::complex<value_type>{0, 0};

	return ret;
}

template<class T>
poly<T>& poly<T>::normalize() {
	const auto lambda_0 = equiv_lambda();

	grid_ *= lambda_0;
	carrier_ /= lambda_0;
	equiv_lambda_ /= lambda_0;
	spline_scale_ *= static_cast<spline_value_type>(lambda_0);

	return *this;
}

template<class T>
poly<T> poly<T>::normalized() const {
	poly<T> ret{*this};

	ret.normalize();

	return ret;
}

template<class T>
typename poly<T>::value_type poly<T>::eval_equiv_lambda() const {
	using namespace std;

	boost::math::quadrature::exp_sinh<value_type> integrator;

	const auto i = integrator.integrate([this] (value_type x) {
		if (x == static_cast<value_type>(0.0) || x == std::numeric_limits<value_type>::infinity())
			return static_cast<value_type>(0.0);

		if (x < static_cast<value_type>(1)) {
			return pow(x, static_cast<value_type>(1.0/6.0)) * this->regular(x);
		}

		return pow(x, -static_cast<value_type>(11.0/6.0)) * this->operator()(x);
	});

	return static_cast<value_type>(3.28) * pow(i, -static_cast<value_type>(6.0/7.0));
}


template<class T>
poly(const spectral_response<T>& response, std::size_t size, T carrier) -> poly<T>;
template<class T>
poly(const spectral_response<T>& response, std::size_t size) -> poly<T>;


extern template class poly<float>;
extern template class poly<double>;
extern template class poly<long double>;

} // sf
} // weif

#endif // _WEIF_SF_POLY_H


