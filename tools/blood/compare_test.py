#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests that `compare.py` never calls it good when a program crashed, hung or ran nothing. Needs no build."""

import unittest
from pathlib import Path

import compare

DONE = "[  PASSED  ] 1 test.\n"


class FakeBuild:
    """Prints the same text for every program, and gives the same exit code."""
    label, config, folder, bin = "fake", "", Path(__file__).parent, Path()

    def __init__(self, output, code):
        self.result = output, code

    def run(self, _command, _name):
        return self.result


class CompareTest(unittest.TestCase):
    def is_good(self, name, output, code):
        return self.verdict(name, output, code) == "good"

    def verdict(self, name, output, code):
        """The verdict when both builds do the same."""
        build = FakeBuild(output, code)
        if name == "tests":
            results = compare.run_suite(build, Path("some_test"), "Suite")
        else:
            results = compare.run_check(build, name)
        return compare.report(name, results, results, [])

    def test_suite(self):
        self.assertTrue(self.is_good("tests", "[       OK ] Suite.a (0 ms)\n" + DONE, 0))
        self.assertTrue(self.is_good("tests", "[  FAILED  ] Suite.a (0 ms)\n[  PASSED  ] 0 tests.\n", 1))
        self.assertFalse(self.is_good("tests", "[       OK ] Suite.a (0 ms)\n" + DONE, 1), "failed outside of a test")
        self.assertFalse(self.is_good("tests", "[  FAILED  ] Suite.a (0 ms)\n" + DONE, 0), "failed without telling")
        self.assertFalse(self.is_good("tests", "[       OK ] Suite.a (0 ms)\n", 3), "crashed")
        self.assertFalse(self.is_good("tests", "[       OK ] Suite.a (0 ms)\n", 0), "stopped early")
        self.assertFalse(self.is_good("tests", "[       OK ] Suite.a (0 ms)\nTimed out", -1), "hung")
        self.assertFalse(self.is_good("tests", "", 0), "printed nothing")
        self.assertFalse(self.is_good("tests", "[  PASSED  ] 0 tests.\n", 0), "ran nothing")

    def test_skipped_suite(self):
        some = "[  SKIPPED ] Suite.a (0 ms)\n"
        self.assertEqual(self.verdict("tests", some + DONE, 0), "skipped")
        self.assertEqual(self.verdict("tests", some + "[       OK ] Suite.b (0 ms)\n" + DONE, 0), "good")

    def test_check(self):
        self.assertTrue(self.is_good("mesh", "RES a 0123456789abcdef\n", 0))
        self.assertFalse(self.is_good("mesh", "RES a FAILED line 1: no effect\n", 0))
        self.assertFalse(self.is_good("mesh", "RES a 0123456789abcdef\n", 1), "crashed")
        self.assertFalse(self.is_good("mesh", "", 0), "ran nothing")
        for output in ("RES a 0123456789abcdef\nRES b SKIPPED no fluids\n", "RES b SKIPPED no fluids\n"):
            self.assertEqual(self.verdict("mesh", output, 0), "skipped")
        self.assertEqual(self.verdict("mesh", "RES a FAILED line 1: no\nRES b SKIPPED no fluids\n", 0), "wrong")

    def test_no_cases(self):
        for name in ("mesh", "tests"):
            self.assertEqual(compare.report(name, {}, {}, []), "wrong")

    def test_list(self):
        compare_glob = Path.glob
        Path.glob = lambda *_args: [Path("some_test")]
        try:
            self.assertEqual(len(compare.test_suites(FakeBuild("Suite.\n  a\n", 0))), 1)
            for output, code in (("", 0), ("", 1), ("Suite.\n  a\n", 3)):
                with self.assertRaises(SystemExit):
                    compare.test_suites(FakeBuild(output, code))
        finally:
            Path.glob = compare_glob


if __name__ == "__main__":
    unittest.main()
