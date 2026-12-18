/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Copyright (C) 2022-2023  Matwey V. Kornilov <matwey.kornilov@gmail.com>
 */

#ifndef _WEIF_ERROR_H
#define _WEIF_ERROR_H

#include <format>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <weif_export.h>

namespace weif {

/**
 * @brief Base exception class for weif library errors
 *
 * Inherits from std::runtime_error to provide standard exception handling.
 * Used as base class for all weif-specific exceptions.
 */
struct WEIF_EXPORT error:
	public std::runtime_error {

	/**
	 * @brief Construct with string message
	 * @param what Error description
	 */
	error(const std::string& what);

	/**
	 * @brief Construct with C-string message
	 * @param what Error description
	 */
	error(const char* what);
};

/**
 * @brief Exception thrown for non-uniform grid input
 *
 * Indicates that input data expected to form a uniform grid
 * contains inconsistent spacing between values.
 *
 * @see uniform_grid
 */
struct WEIF_EXPORT non_uniform_grid:
	public error {

private:
	template<class T>
	static std::string message(std::size_t position, const T& actual, const T& expected) {
		if constexpr (std::is_arithmetic_v<T>) {
			return std::format("Non uniform input grid at position {}, actual value {}, expected {}", position, actual, expected);
		} else {
			std::ostringstream actual_text, expected_text;
			actual_text << std::setprecision(std::numeric_limits<T>::max_digits10) << actual;
			expected_text << std::setprecision(std::numeric_limits<T>::max_digits10) << expected;
			return std::format("Non uniform input grid at position {}, actual value {}, expected {}", position, actual_text.str(), expected_text.str());
		}
	}

public:
	/**
	 * @brief Construct with position and value details
	 * @tparam T Numeric type of the grid values
	 * @param position Index where non-uniformity was detected
	 * @param actual Value found at the position
	 * @param expected Value expected for uniform grid
	 *
	 * Formats an error message showing:
	 * - Position of the inconsistency
	 * - Actual value encountered
	 * - Expected uniform value
	 */
	template<class T>
	non_uniform_grid(std::size_t position, T actual, T expected):
		error(message(position, actual, expected)) {}
};

/**
 * @brief Exception thrown for incompatible grid operations
 *
 * Indicates that two grids cannot be combined or compared because they have:
 * - Different spacing
 * - Misaligned origins
 * - No overlapping range
 *
 * @see uniform_grid
 */
struct WEIF_EXPORT mismatched_grids:
	public error {

	/**
	 * @brief Construct with default message
	 *
	 * Creates exception indicating grids cannot be combined due to
	 * incompatible spacing or alignment.
	 */
	mismatched_grids() noexcept;
};

/**
 * @brief Exception thrown when both grid and data are empty
 *
 * Indicates that the spectral response was constructed with an empty
 * wavelength grid and an empty data array.
 *
 * @see spectral_response
 */
struct WEIF_EXPORT empty_grid_data:
	public error {

	/**
	 * @brief Construct with default message
	 */
	empty_grid_data() noexcept;
};

/**
 * @brief Exception thrown when grid and data sizes do not match
 *
 * Indicates that the spectral response data array size does not match
 * the size of the wavelength grid.
 *
 * @see spectral_response
 */
struct WEIF_EXPORT mismatched_grid_data:
	public error {

	/**
	 * @brief Construct with grid and data sizes
	 * @param grid_size Number of points in the grid
	 * @param data_size Number of elements in the data array
	 */
	mismatched_grid_data(std::size_t grid_size, std::size_t data_size);
};

} // weif

#endif // _WEIF_ERROR_H
