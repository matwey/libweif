/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Copyright (C) 2022-2023  Matwey V. Kornilov <matwey.kornilov@gmail.com>
 */

#include <sstream>

#include <cppunit/TestAssert.h>
#include <cppunit/TestCase.h>
#include <cppunit/Portability.h>
#include <cppunit/extensions/HelperMacros.h>
#include <cppunit/extensions/TestFactoryRegistry.h>
#include <cppunit/ui/text/TestRunner.h>

#include <weif/spectral_response.h>


class test_spectral_response_suite: public CppUnit::TestCase {
CPPUNIT_TEST_SUITE(test_spectral_response_suite);
CPPUNIT_TEST(test_make_from_file_decimal_grid);
CPPUNIT_TEST_SUITE_END();

public:
	/* Grid 0.1, 0.2, ..., 1.0 is not uniform when parsed as float
	 * (0.1f + 6 * (0.2f - 0.1f) != 0.7f), but it is uniform in decimal. */
	void test_make_from_file_decimal_grid() {
		std::ostringstream out;
		for (int i = 1; i <= 10; ++i)
			out << (i / 10) << '.' << (i % 10) << ' ' << i << ".0\n";

		std::istringstream in(out.str());
		const auto sr = weif::spectral_response<float>::make_from_file(in);

		CPPUNIT_ASSERT_EQUAL(std::size_t{10}, sr.grid().size());
		CPPUNIT_ASSERT_DOUBLES_EQUAL(0.1, sr.grid().origin(), 1e-6);
		CPPUNIT_ASSERT_DOUBLES_EQUAL(0.1, sr.grid().delta(), 1e-6);
		CPPUNIT_ASSERT_DOUBLES_EQUAL(10.0, sr.data()(9), 1e-6);
	}
};

CPPUNIT_TEST_SUITE_REGISTRATION(test_spectral_response_suite);

int main(int argc, char* argv[]) {
	CppUnit::TextUi::TestRunner runner;
	runner.addTest(CppUnit::TestFactoryRegistry::getRegistry().makeTest());
	return runner.run() ? 0 : 1;
}
