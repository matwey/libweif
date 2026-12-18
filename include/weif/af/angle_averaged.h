/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Copyright (C) 2022-2023  Matwey V. Kornilov <matwey.kornilov@gmail.com>
 */

#ifndef _WEIF_AF_ANGLE_AVERAGED_H
#define _WEIF_AF_ANGLE_AVERAGED_H

#include <cstdlib>
#include <utility>

#include <boost/math/interpolators/cardinal_cubic_b_spline.hpp>
#include <boost/math/quadrature/tanh_sinh.hpp>

#include <xtensor/core/xmath.hpp>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/misc/xmanipulation.hpp>

#include <weif/error.h>
#include <weif/uniform_grid.h>
#include <weif_export.h>


namespace weif {
namespace af {

template<class T>
class WEIF_TEMPLATE_EXPORT angle_averaged {
public:
	using value_type = T;

private:
	uniform_grid<value_type> grid_;
	boost::math::interpolators::cardinal_cubic_b_spline<value_type> af_;

	template<class E>
	static auto make_spline(const xt::xexpression<E>& values) {
		const auto& samples = values.derived_cast();
		if (samples.size() < 3)
			throw insufficient_interpolation_data{samples.size(), 3};

		return boost::math::interpolators::cardinal_cubic_b_spline<value_type>{
			samples.begin(), samples.end(), 0, 1, 0, 0};
	}

	template<class AF>
	static auto integrate_aperture_function(AF&& aperture_filter, std::size_t size) {
		using boost::math::quadrature::tanh_sinh;

		if (size < 3)
			throw insufficient_interpolation_data{size, 3};

		auto integrator = std::make_unique<tanh_sinh<value_type>>();

		return xt::make_lambda_xfunction([
			integrator = std::move(integrator),
			aperture_filter = std::forward<AF>(aperture_filter)] (value_type z) -> value_type {

			const auto tol = std::pow(std::numeric_limits<value_type>::epsilon(), static_cast<value_type>(2.0/3.0));
			const auto u = (static_cast<value_type>(1) - z) / z;

			return integrator->integrate([u, &aperture_filter] (value_type phi, value_type theta) noexcept {
				using namespace std;
				using boost::math::cos_pi;
				using boost::math::sin_pi;

				if (isinf(u)) {
					return aperture_filter(u, static_cast<value_type>(0));
				}

				const auto c = abs(phi) < static_cast<value_type>(0.5) ? cos_pi(phi) : -cos_pi(theta);
				const auto s = abs(phi) < static_cast<value_type>(0.5) ? sin_pi(phi) : sin_pi(theta);
				const auto ux = u * c;
				const auto uy = u * s;

				return aperture_filter(ux, uy);
			}, tol) / 2;
		}, xt::linspace(static_cast<value_type>(0), static_cast<value_type>(1), size));
	}

	template<class E>
	explicit angle_averaged(const xt::xexpression<E>& values):
		grid_{static_cast<value_type>(0), static_cast<value_type>(1) / (values.derived_cast().size() - 1), values.derived_cast().size()},
		af_{make_spline(values)} {}

public:
	template<class AF>
	angle_averaged(AF&& aperture_filter, std::size_t size):
		angle_averaged(integrate_aperture_function(std::forward<AF>(aperture_filter), size)) {}

	value_type operator() (value_type u) const noexcept {
		const value_type z = (static_cast<value_type>(1) / (static_cast<value_type>(1) + u) - grid_.origin()) / grid_.delta();

		return af_(z);
	}

	value_type operator() (value_type ux, value_type uy) const noexcept {
		return this->operator()(std::hypot(ux, uy));
	}

	template<class E>
	auto operator() (const xt::xexpression<E>& e) const noexcept {
		return xt::make_lambda_xfunction([this] (const auto& x) { return this->operator()(x); }, e.derived_cast());
	}

	template<class E1, class E2>
	auto operator() (const xt::xexpression<E1>& e1, const xt::xexpression<E2>& e2) const noexcept {
		return this->operator()(xt::sqrt(xt::square(e1.derived_cast()) + xt::expand_dims(xt::square(e2.derived_cast()),1)));
	}
};

template<class AF>
angle_averaged(AF&&, std::size_t) -> angle_averaged<typename std::decay_t<AF>::value_type>;

} // af
} // weif

#endif // _WEIF_AF_ANGLE_AVERAGED_H
