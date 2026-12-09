"""One entry point for repeatable local experiments, tests and reports."""
import argparse
import subprocess
import sys
import lab
import create_lab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-only", action="store_true")
    args = parser.parse_args()
    if not args.reports_only:
        print("Checking research boundaries…", flush=True)
        subprocess.run([sys.executable, "-m", "unittest", "test_research_integrity"], cwd=lab.ROOT, check=True)
        print("Build: all nine participants", flush=True)
        lab.run_baseline(range(1, 10), progress=print)
        print("Iterate: all nine participants", flush=True)
        lab.run_alignment(range(1, 10), progress=print)
        if not (lab.ROOT / "protocols" / "create-v1-frozen.json").exists():
            create_lab.run_development(progress=print)
        from frozen_integrity import check
        check()
        print("Create: frozen held-out evaluation", flush=True)
        create_lab.run_evaluation(progress=print)
    from make_project_materials import build
    build()
    print("Project ready. All previous runs are preserved.", flush=True)


if __name__ == "__main__":
    main()
