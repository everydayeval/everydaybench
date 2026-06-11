from .base import CheckResult


def print_report(title: str, results: list[CheckResult]) -> int:
    print(title)
    for result in results:
        print(f"{result.status} {result.name}: {result.message}")

    failures = [result for result in results if result.status == "FAIL" and result.required]
    if failures:
        print("FAILED")
        return 1
    print("PASSED")
    return 0
