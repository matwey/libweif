/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Copyright (C) 2022-2023  Matwey V. Kornilov <matwey.kornilov@gmail.com>
 */

#ifndef _WEIF_DETAIL_CUBIC_SPLINE_H
#define _WEIF_DETAIL_CUBIC_SPLINE_H

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <vector>

#include <boost/math/interpolators/cardinal_cubic_b_spline.hpp>

#include <xtensor/core/xmath.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>


namespace weif {
namespace detail {

template<class T>
struct first_order_boundary {
	using value_type = T;

	value_type left;
	value_type right;
};

template<class T>
first_order_boundary(T, T) -> first_order_boundary<std::decay_t<T>>;

template<class T>
struct second_order_boundary {
	using value_type = T;

	value_type left;
	value_type right;

	constexpr second_order_boundary():
		left{0},
		right{0} {}

	constexpr second_order_boundary(value_type left, value_type right):
		left{left},
		right{right} {}
};

template<class T>
second_order_boundary(T, T) -> second_order_boundary<std::decay_t<T>>;

template<class T> class cubic_spline {
public:
	using value_type = T;
	using boundary_type = std::variant<first_order_boundary<T>, second_order_boundary<T>>;

private:
	xt::xtensor<T, 1> values_;
	xt::xtensor<T, 1> d2_;
	using spline_value_type = std::conditional_t<std::is_same_v<value_type, float>, double, value_type>;
	using spline_type = boost::math::interpolators::cardinal_cubic_b_spline<spline_value_type>;
	spline_type spline_;
	value_type scale_{1};
	value_type offset_{0};

	static spline_type make_spline(const xt::xtensor<T, 1>& values, const boundary_type& boundary) {
		const auto n = values.size();
		if (n < 2)
			throw std::invalid_argument("Spline interpolation requires at least two points");
		const std::vector<spline_value_type> samples(values.begin(), values.end());

		auto derivatives = std::visit([&] (const auto& b) -> first_order_boundary<spline_value_type> {
			using boundary_value_type = std::decay_t<decltype(b)>;
			if constexpr (std::is_same_v<boundary_value_type, first_order_boundary<value_type>>) {
				return {b.left, b.right};
			} else {
				if (n == 2) {
					const auto difference = samples[1] - samples[0];
					return {difference - (2 * b.left + b.right) / 6,
						difference + (b.left + 2 * b.right) / 6};
				}

				// Solve for endpoint slopes whose Boost spline has the requested curvatures.
				const spline_type base{samples.begin(), samples.end(), 0, 1, 0, 0};
				const std::vector<spline_value_type> zeros(n, 0);
				const spline_type left{zeros.begin(), zeros.end(), 0, 1, 1, 0};
				const spline_type right{zeros.begin(), zeros.end(), 0, 1, 0, 1};
				const auto end = static_cast<spline_value_type>(n - 1);
				const auto a = left.double_prime(0);
				const auto c = left.double_prime(end);
				const auto d = right.double_prime(end);
				const auto e = right.double_prime(0);
				const auto l = b.left - base.double_prime(0);
				const auto r = b.right - base.double_prime(end);
				const auto determinant = a * d - e * c;
				return {(l * d - e * r) / determinant, (a * r - l * c) / determinant};
			}
		}, boundary);

		if (n == 2) {
			const std::array<spline_value_type, 3> half_samples{samples[0],
				(samples[0] + samples[1]) / 2 + (derivatives.left - derivatives.right) / 8,
				samples[1]};
			return {half_samples.begin(), half_samples.end(), 0, static_cast<spline_value_type>(0.5),
				derivatives.left, derivatives.right};
		}
		return {samples.begin(), samples.end(), 0, 1, derivatives.left, derivatives.right};
	}

public:
	template<class E>
	cubic_spline(const xt::xexpression<E>& e, const boundary_type& boundary = second_order_boundary<T>{}):
		values_{e.derived_cast()},
		d2_{values_.shape()},
		spline_{make_spline(values_, boundary)} {
		for (std::size_t i = 0; i < values_.size(); ++i)
			d2_(i) = spline_.double_prime(static_cast<value_type>(i));
	}

	const auto& values() const noexcept { return values_; }
	const auto& double_primes() const noexcept { return d2_; }

	auto size() const noexcept { return values_.size(); }

	value_type operator() (const value_type x) const noexcept {
		if (x >= 0 && x <= static_cast<value_type>(values_.size() - 1)) {
			const auto index = static_cast<std::size_t>(x);
			if (x == static_cast<value_type>(index))
				return values_(index);
		}
		return scale_ * spline_(x) + offset_;
	}

	template<class E>
	auto operator() (const xt::xexpression<E>& e) const noexcept {
		return xt::make_lambda_xfunction([this] (const auto& x) {
			return this->operator()(x);
		}, e.derived_cast());
	}

	template<class U>
	auto operator+ (const U x) const noexcept {
		auto ret{*this};

		ret += x;

		return ret;
	}
	template<class U>
	auto operator- (const U x) const noexcept {
		auto ret{*this};

		ret -= x;

		return ret;
	}
	template<class U>
	auto operator* (const U x) const noexcept {
		auto ret{*this};

		ret *= x;

		return ret;
	}
	template<class U>
	auto operator/ (const U x) const noexcept {
		auto ret{*this};

		ret /= x;

		return ret;
	}

	template<class U>
	cubic_spline<T>& operator+= (const U x) noexcept {
		values_ += x;
		offset_ += x;

		return *this;
	}
	template<class U>
	cubic_spline<T>& operator-= (const U x) noexcept {
		values_ -= x;
		offset_ -= x;

		return *this;
	}
	template<class U>
	cubic_spline<T>& operator*= (const U x) noexcept {
		values_ *= x;
		d2_ *= x;
		scale_ *= x;
		offset_ *= x;

		return *this;
	}
	template<class U>
	cubic_spline<T>& operator/= (const U x) noexcept {
		values_ /= x;
		d2_ /= x;
		scale_ /= x;
		offset_ /= x;

		return *this;
	}
};

template<class E>
cubic_spline(const xt::xexpression<E>& e) ->
	cubic_spline<typename std::decay_t<E>::value_type>;

template<class E>
cubic_spline(const xt::xexpression<E>& e, const typename cubic_spline<typename std::decay_t<E>::value_type>::boundary_type&) ->
	cubic_spline<typename std::decay_t<E>::value_type>;

} // detail
} // weif

#endif // _WEIF_DETAIL_CUBIC_SPLINE_H
