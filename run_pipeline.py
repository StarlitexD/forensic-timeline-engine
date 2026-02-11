import subprocess
import sys

def run_step(description, command):
    print(f"\n[+] {description}")
    result = subprocess.run(
        [sys.executable] + command,
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        print(result.stderr)
        print("[-] Pipeline failed.")
        sys.exit(1)
    else:
        print(result.stdout)

def main():
    run_step(
        "Running normalization and deduplication",
        ["src/normalizer.py"]
    )

    run_step(
        "Running K-way timeline merge",
        ["src/kway_merge.py"]
    )

    run_step(
        "Running semantic search",
        ["src/semantic_search.py"]
    )

    print("\n[✓] Pipeline completed successfully.")

if __name__ == "__main__":
    main()
