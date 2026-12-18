/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <cppunit/TestAssert.h>
#include <cppunit/TestCase.h>
#include <cppunit/extensions/HelperMacros.h>
#include <cppunit/extensions/TestFactoryRegistry.h>
#include <cppunit/ui/text/TestRunner.h>

#include <weif/spectral_response.h>
#include <weif/sf/poly.h>

class test_spectral_response_suite: public CppUnit::TestCase {
CPPUNIT_TEST_SUITE(test_spectral_response_suite);
CPPUNIT_TEST(test_decimal_grid);
CPPUNIT_TEST(test_non_uniform_grid);
CPPUNIT_TEST(test_decimal_precision_matches_grid_type);
CPPUNIT_TEST(test_invalid_decimal_grid);
CPPUNIT_TEST(test_custom_check_type);
CPPUNIT_TEST(test_single_point);
CPPUNIT_TEST_SUITE_END();

class input_file {
public:
	explicit input_file(const std::string& contents) {
		std::ofstream out{filename};
		out << contents;
	}
	~input_file() { std::remove(filename); }
	static constexpr const char* filename = "test_spectral_response_input.txt";
};

void test_decimal_grid() {
	input_file file{"+400.1 1\n400.2 2\n400.3 3\n400.4 4\n"};
	const auto response = weif::spectral_response<double>::make_from_file(file.filename);

	CPPUNIT_ASSERT_EQUAL(std::size_t(4), response.grid().size());
	CPPUNIT_ASSERT_DOUBLES_EQUAL(400.1, response.grid().origin(), 1e-12);
	CPPUNIT_ASSERT_DOUBLES_EQUAL(0.1, response.grid().delta(), 1e-12);
	CPPUNIT_ASSERT_DOUBLES_EQUAL(3.0, response.data()[2], 1e-12);
	CPPUNIT_ASSERT_DOUBLES_EQUAL(0.3, response.normalized().data()[2], 1e-12);
	const std::vector<std::string> files{file.filename, file.filename};
	const auto stacked = weif::spectral_response<double>::stack_from_files(files.begin(), files.end());
	CPPUNIT_ASSERT_DOUBLES_EQUAL(9.0, stacked.data()[2], 1e-12);
}

void test_non_uniform_grid() {
	input_file file{"400.1 1\n400.2 2\n400.30000000000000000001 3\n"};
	using response_type = weif::spectral_response<double, boost::decimal::decimal128_t>;
	CPPUNIT_ASSERT_THROW(response_type::make_from_file(file.filename), weif::non_uniform_grid);
}

void test_decimal_precision_matches_grid_type() {
	input_file file{"0.1 1\n0.2 2\n0.3000000000000001 3\n"};
	using response_type = weif::spectral_response<double, boost::decimal::decimal64_t>;
	CPPUNIT_ASSERT_THROW(response_type::make_from_file(file.filename), weif::non_uniform_grid);
}

void test_invalid_decimal_grid() {
	input_file file{"400.1x 1\n400.2 2\n"};
	CPPUNIT_ASSERT_THROW(weif::spectral_response<double>::make_from_file(file.filename), std::invalid_argument);
}

void test_custom_check_type() {
	using grid_type = boost::decimal::decimal128_t;
	using response_type = weif::spectral_response<float, grid_type>;
	static_assert(std::is_same_v<response_type, decltype(std::declval<response_type>().normalized())>);
	input_file file{"0.1 1\n0.2 2\n0.3 3\n"};
	const auto response = response_type::make_from_file(file.filename);
	static_assert(std::is_same_v<
		std::decay_t<decltype(std::declval<response_type>().grid())>,
		weif::uniform_grid<grid_type>>);
	CPPUNIT_ASSERT_DOUBLES_EQUAL(0.1, static_cast<double>(response.grid().delta()), 1e-6);
	CPPUNIT_ASSERT_DOUBLES_EQUAL(4.0, response.stacked(response).data()[1], 1e-6);
	const weif::sf::poly<float> filter{response, 16};
	CPPUNIT_ASSERT(filter.carrier() > 0.0f);
}

void test_single_point() {
	input_file file{"400.1 1\n"};
	const auto response = weif::spectral_response<double>::make_from_file(file.filename);
	CPPUNIT_ASSERT_EQUAL(std::size_t(1), response.grid().size());
	CPPUNIT_ASSERT_DOUBLES_EQUAL(1.0, response.grid().delta(), 0.0);
}
};
CPPUNIT_TEST_SUITE_REGISTRATION(test_spectral_response_suite);

int main(int argc, char **argv) {
	CppUnit::TextUi::TestRunner runner;
	CppUnit::TestFactoryRegistry &registry = CppUnit::TestFactoryRegistry::getRegistry();
	runner.addTest(registry.makeTest());
	return !runner.run("", false);
}
