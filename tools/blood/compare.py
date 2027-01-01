#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks that Blender gives exactly the same results with the Blood ports as with the original C++.

    python tools/blood/compare.py ../build_cpp ../build_blood

The first build folder needs WITH_BLOOD=OFF, the second WITH_BLOOD=ON. Both are brought up to date first.
Then every check in `tools/blood/checks/` runs in both, and so do Blender's C++ tests. To run less, add:

    sculpt sound tests              These checks. `tests` are the C++ tests.
    blood/.../file.blood            The checks for this file. Its shim or upstream file work too.
    --since main                    The checks for all files that changed since a commit, also if not committed yet.

If a case differs, C++ itself may give a new result each time. To find out, compare C++ with C++:
`compare.py ../build_cpp ../build_cpp sculpt`. A case that differs there says nothing about Blood.
"""

import argparse
import array
import base64
import os
import re
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import port

ROOT = Path(__file__).resolve().parents[2]
CHECKS = sorted(p.stem for p in (ROOT / "tools/blood/checks").glob("*.py") if p.stem != "common")
# With more threads, C++ adds up floats in a different order on every run.
ONE_THREAD = {"sculpt", "sequencer", "simulation"}
TIMEOUT = 1800
# Files that Git LFS may not have downloaded. The second part is only for the `files` check and the C++ tests.
BLENDER_FILES = ["assets", "release/datafiles"]
TEST_FILES = [f"tests/files/{folder}" for folder in (
    "animation", "blenfont", "depsgraph", "imbuf_io", "io_tests/fbx", "io_tests/obj", "io_tests/ply", "io_tests/stl",
    "io_tests/svg", "modeling/geometry_nodes/import", "modifier_stack", "sequence_editing", "usd")]
EMPTY_TESTS = {"libmv_resect_test"}  # Upstream's program without any test in it.
EXE = ".exe" if os.name == "nt" else ""

RESULT = re.compile(r"RES (\S+) ([0-9a-f]{16}|FAILED .*|SKIPPED .*)")
TEST_RESULT = re.compile(r"\[ +(OK|FAILED|SKIPPED) +\] (\w[\w/]*\.[\w/]+)")
TRAP_MARK = "/* Logs refused calls. */"
TRAP_LOGGER = TRAP_MARK + """
#ifdef __cplusplus
extern "C++" {
#include <cstdio>
#include <cstdlib>
#include <mutex>
inline void blood_log_trap(const char *name)
{
  const char *path = getenv("BLOOD_TRAP_LOG");
  if (const int code = path ? blood_last_trap_code() : 0) {
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    if (FILE *file = fopen(path, "a")) {
      fprintf(file, "%s: %d %s\\n", name, code, blood_last_trap_msg());
      fclose(file);
    }
  }
}
"""


def require_files(folders: list[str]) -> None:
    """Git LFS leaves small placeholders until someone asks for the real files."""
    for folder in folders:
        paths = [path for path in (ROOT / folder).rglob("*") if path.is_file()]
        if not paths or any(p.stat().st_size < 200 and b"git-lfs.github.com" in p.read_bytes() for p in paths):
            sys.exit(f"The files in {folder} aren't downloaded yet. Run this first:\n"
                     f"    git lfs pull --include \"{','.join(folders)}\"")


class Build:
    def __init__(self, folder: Path, label: str):
        self.folder, self.label = folder.resolve(), label
        cache = self.folder / "CMakeCache.txt"
        if not cache.exists():
            sys.exit(f"{folder} is not a build folder. `blood/README.md` shows how to make one.")
        self.options = dict(re.findall(r"^([A-Z]\w+):\w+=(.*)$", cache.read_text(encoding="utf-8"), re.M))
        self.source = Path(self.options["CMAKE_HOME_DIRECTORY"]).resolve()
        self.with_blood = self.has("WITH_BLOOD")
        # Visual Studio and others like it make a folder per configuration.
        self.config = "Release" if re.search("Visual Studio|Multi-Config|Xcode",
                                             self.options["CMAKE_GENERATOR"]) else ""
        self.bin = Path(self.options["CMAKE_INSTALL_PREFIX"].replace("${BUILD_TYPE}", self.config)).resolve()
        self.logs = self.folder / "blood_compare"
        self.logs.mkdir(exist_ok=True)

    def has(self, option: str) -> bool:
        """If an option is on, in any spelling that CMake knows."""
        return self.options.get(option, "").upper() in {"ON", "TRUE", "YES", "Y", "1"}

    def make(self, target: str) -> None:
        print(f"Building {self.folder} ({target})", flush=True)
        log = self.logs / "build.log"
        with open(log, "wb") as file:
            command = ("cmake", "--build", self.folder, "--config", "Release", "--target", target)
            code = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT).returncode
        if code:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            print("\n".join([line for line in lines if re.search(r"\berror\b|FAILED", line)][:20] or lines[-20:]))
            if os.name == "nt" and "INCLUDE" not in os.environ:
                print("Run this from the 'x64 Native Tools Command Prompt for VS 2022', so CMake finds the compiler.")
            sys.exit(f"The build failed, so nothing was compared. Full log: {log}")

    def run(self, command: list, name: str) -> tuple[str, int]:
        """Runs a program without the user's own settings. Returns what it printed, and its exit code."""
        # Variables like `BLENDER_USER_CONFIG` would win from the temporary folder below.
        env = {key: value for key, value in os.environ.items() if not key.upper().startswith("BLENDER_")}
        env |= {"BLOOD_TRAP_LOG": str(self.logs / f"{name}.traps"), "PYTHONUTF8": "1"}
        if os.name == "nt":  # The C++ tests need the libraries of the installed Blender.
            env["PATH"] = os.pathsep.join((str(self.bin), str(self.bin / "blender.shared"), env["PATH"]))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as settings:
            env["BLENDER_USER_RESOURCES"] = settings
            try:
                done = subprocess.run(
                    [str(part) for part in command], env=env, cwd=settings, timeout=TIMEOUT,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                output, code = done.stdout, done.returncode
            except subprocess.TimeoutExpired as ex:
                output, code = (ex.stdout or b"") + b"\nTimed out", -1
        text = output.decode("utf-8", errors="replace").replace("\r", "")
        (self.logs / f"{name}.log").write_text(text, encoding="utf-8")
        return text, code


def set_trap_logging(build: Build, enable: bool) -> None:
    """
    Blood refuses a bad call by returning zero, which is easy to miss. This adds a logger to the header that Blood
    generates, around every function the shims call. All shims then rebuild, so it isn't on by default.
    """
    header = build.folder / "blood/blender_blood.h"
    if header.exists() and TRAP_MARK in header.read_text(encoding="utf-8") and not enable:
        header.unlink()  # The build makes a clean one.
    if not enable:
        return
    build.make("blender_blood_build")
    text = header.read_text(encoding="utf-8")
    if TRAP_MARK in text:
        return
    code, macros = TRAP_LOGGER, ""
    for returns, name in re.findall(r"^extern ([^;(]*?)\b(bld_\w+)\(", text, re.M):
        call = f"{name}(args...); blood_log_trap(\"{name}\");"
        body = call if returns.strip() == "void" else f"auto result = {call} return result;"
        code += f"template<typename... Args> inline auto logged_{name}(Args... args) {{ {body} }}\n"
        macros += f"#define {name}(...) logged_{name}(__VA_ARGS__)\n"
    end = text.rindex("#ifdef __cplusplus")
    header.write_text(f"{text[:end]}{code}}}\n{macros}#endif\n\n{text[end:]}", encoding="utf-8", newline="\n")


def run_check(build: Build, name: str) -> dict[str, str]:
    """Every case of a check, with its hash or error."""
    threads = ["--threads", "1"] if name in ONE_THREAD else []
    script = ROOT / "tools/blood/checks" / f"{name}.py"
    output, code = build.run([
        build.bin / f"blender{EXE}", "--background", *threads, "--factory-startup",
        "--python-exit-code", "1", "--python", script], f"{name}.{build.label}")
    results = dict(RESULT.findall(output))
    if code or not results:
        results["(whole_check)"] = f"ERROR Blender stopped early, exit code {code}"
    return results


def test_suites(build: Build) -> list[tuple[Path, str]]:
    """Every suite in the C++ tests. Each runs on its own, so one crash can't hide the rest."""
    folder = build.folder / "bin/tests" / build.config
    programs = [p for p in sorted(folder.glob(f"*_test{EXE}")) if "performance" not in p.name]
    if not programs:
        sys.exit(f"{build.folder} has no C++ tests. Configure it with -DWITH_GTESTS=ON.")
    suites = []
    for program in programs:
        output, code = build.run([program, "--gtest_list_tests", *TEST_ARGS], f"tests.{program.stem}.{build.label}")
        found = re.findall(r"^(\w[\w/]*)\.(?:\s|$)", output, re.M)
        if code or not found and program.stem not in EMPTY_TESTS:
            sys.exit(f"{program} doesn't list its tests, exit code {code}. Nothing was compared.")
        suites += [(program, suite) for suite in found]
    return suites


TEST_ARGS = ["--test-assets-dir", ROOT / "tests/files", "--test-release-dir", ROOT / "release"]


def run_suite(build: Build, program: Path, suite: str) -> dict[str, str]:
    name = f"tests.{program.stem}.{suite.replace('/', '_')}.{build.label}"
    output, code = build.run([program, f"--gtest_filter={suite}.*", *TEST_ARGS], name)
    results = {f"{program.stem}:{test}": result for result, test in TEST_RESULT.findall(output)}
    # The exit code is 1 if a test failed, and 0 if none did. The last line is missing if the program stopped early.
    if code != int("FAILED" in results.values()) or not results or "[  PASSED  ]" not in output:
        results[f"{program.stem}:{suite}"] = f"ERROR stopped early, ran nothing or hides a failure, exit code {code}"
    return results


def same(first: str | None, second: str | None) -> bool:
    """If two results are the same, or near enough for a case that allows it, see `case_near`."""
    if first == second:
        return True
    parts = [(result or "").split() for result in (first, second)]
    if any(len(part) != 3 or part[0] != "NEAR" for part in parts) or parts[0][1] != parts[1][1]:
        return False
    a, b = (array.array("f", zlib.decompress(base64.b64decode(part[2]))) for part in parts)
    limit = float(parts[0][1])
    return len(a) == len(b) and all(abs(x - y) <= limit and (x == 0) == (y == 0) for x, y in zip(a, b))


def report(name: str, first: dict[str, str], second: dict[str, str], traps: list[str]) -> str:
    """Prints one line for a check, and more only if something is wrong. Returns `good`, `skipped` or `wrong`."""
    cases = sorted(first.keys() | second.keys())
    differ = [case for case in cases if not same(first.get(case), second.get(case))]
    failed = [case for case in cases if case not in differ and first[case].startswith(("FAILED", "ERROR"))]
    skipped = [case for case in cases if case not in differ and first[case].startswith("SKIPPED")]
    count = len(cases) - len(skipped)
    verdict = f"DIFFERENT in {len(differ)} of {count}" if differ else f"identical, {count} cases"
    print(f"{name:<18} {verdict}{f', {len(skipped)} SKIPPED' if skipped else ''}")
    for case in differ[:20]:
        print(f"    {case}: {first.get(case, 'missing')[:300]} -> {second.get(case, 'missing')[:300]}")
    if len(differ) > 20:
        print(f"    and {len(differ) - 20} more")
    for case in failed[:20] + skipped[:20]:
        print(f"    in both builds: {case} {first[case]}")
    for trap in sorted(set(traps))[:20]:
        print(f"    refused by Blood, {traps.count(trap)} times: {trap}")
    sys.stdout.flush()
    # A C++ test that fails in both builds is upstream's problem. Anything else that fails didn't check anything.
    tolerated = name == "tests" and all(first[case].startswith("FAILED") for case in failed)
    if not cases or differ or traps or failed and not tolerated:
        return "wrong"
    # Upstream's C++ tests may skip what a computer can't do. A skipped case of ours leaves a port unchecked.
    return "skipped" if skipped and (name != "tests" or not count) else "good"


def choose_checks(wanted: list[str], since: str | None) -> list[str]:
    """Turns names of checks and files into names of checks."""
    known = {*CHECKS, "tests"}
    names = set()
    for item in wanted:
        if item in known or item == "all":
            names.add(item)
        elif (ROOT / item).is_file():
            names.update(port.checks_for((ROOT / item).resolve().relative_to(ROOT).as_posix()))
        else:
            sys.exit(f"{item} is not a file, and not one of these: {', '.join(sorted(known))}, all")
    if since:
        changed = port.git("diff", "--name-only", since).splitlines()
        changed += port.git("ls-files", "--others", "--exclude-standard").splitlines()
        ported = {path for _, _, path, _ in port.stamps()}
        for path in changed:
            ours = path.startswith(("blood/", "tools/blood/checks/")) and not path.endswith(".md")
            if ours or path in ported or path in port.HOOKS:
                names.update(port.checks_for(path))
    if "all" in names or not (wanted or since):
        names = known
    return sorted(names & known)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_cpp", type=Path)
    parser.add_argument("build_blood", type=Path)
    parser.add_argument("checks", nargs="*", metavar="CHECK", help=f"{', '.join(CHECKS)}, tests, all, or a file")
    parser.add_argument("--since", metavar="COMMIT", help="run the checks for all files that changed since then")
    parser.add_argument("--no-build", action="store_true", help="use the builds as they are")
    parser.add_argument("--log-traps", action="store_true", help="also list calls that Blood refused (rebuilds a lot)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 4), help="programs to run at once")
    args = parser.parse_args()
    if args.log_traps and args.no_build:
        parser.error("--log-traps has to build")
    names = choose_checks(args.checks, args.since)
    if not names:
        print("No ports or checks changed, so there is nothing to compare.")
        return 0
    print("Checks:", *names)

    require_files(BLENDER_FILES + (TEST_FILES if {"files", "tests"} & set(names) else []))
    cpp, blood = Build(args.build_cpp, "cpp"), Build(args.build_blood, "blood")
    if cpp.with_blood:
        parser.error("the first build folder must have WITH_BLOOD=OFF")
    if cpp.folder == blood.folder:
        print("Comparing C++ with itself")
        blood.label = "cpp_again"
    elif not blood.with_blood:
        parser.error("the second build folder must have WITH_BLOOD=ON")
    elif cpp.bin == blood.bin:
        parser.error(f"both builds install to {cpp.bin}, so one would overwrite the other")

    problems = [f"{build.folder} was built from {build.source}, not from {ROOT}"
                for build in {cpp.folder: cpp, blood.folder: blood}.values() if build.source != ROOT]
    for name in sorted(cpp.options.keys() | blood.options.keys()):
        values = cpp.options.get(name), blood.options.get(name)
        if name.startswith(("WITH_", "CMAKE_BUILD_TYPE")) and name != "WITH_BLOOD" and values[0] != values[1]:
            problems.append(f"{name} is {values[0]} in one build and {values[1]} in the other")
    for build in (cpp, blood):
        if build.has("WITH_ASSERT_RELEASE"):
            print(f"WARNING: {build.folder} has WITH_ASSERT_RELEASE=ON. Then C++ stops in some cases, and is slow.")
    if args.no_build:
        for problem in ["the builds are used as they are, and may be out of date", *problems]:
            print(f"WARNING: {problem}")
    elif problems:
        parser.error("; ".join(problems))
    else:
        cpp.make("install")
        if blood.with_blood:
            set_trap_logging(blood, args.log_traps)
            blood.make("install")

    builds = (cpp, blood)
    for build in builds:
        if not (build.bin / f"blender{EXE}").exists():
            sys.exit(f"There is no Blender in {build.bin}. Build the `install` target first.")
    for build in builds:
        for old in build.logs.glob("*.traps"):
            old.unlink()
    suites = [test_suites(build) if "tests" in names else [] for build in builds]
    verdicts = set()
    if "compositor" in names and not cpp.has("WITH_FFTW3"):
        print("SKIPPED: fog glow glare, as the builds have WITH_FFTW3=OFF")
        verdicts.add("skipped")
    with ThreadPoolExecutor(args.jobs) as pool:
        # Each check has a list of programs to run in each build. They all run at once, the reports come in order.
        work = {name: [[pool.submit(run_check, build, name)] for build in builds] for name in names if name != "tests"}
        if "tests" in names:
            work["tests"] = [[pool.submit(run_suite, build, *s) for s in found] for build, found in zip(builds, suites)]
        for name, sides in work.items():
            first, second = ({k: v for future in side for k, v in future.result().items()} for side in sides)
            traps = [t for p in blood.logs.glob(f"{name}.*traps") for t in p.read_text(errors="replace").splitlines()]
            verdicts.add(report(name, first, second, traps))
    if "wrong" in verdicts:
        print("NOT the same, or not checked")
    elif "skipped" in verdicts:
        print("NOT fully checked: what ran is the same, but some cases were skipped")
    else:
        print("All good")
    print(f"Logs: {blood.logs}")
    return 0 if verdicts == {"good"} else 1


if __name__ == "__main__":
    sys.exit(main())
