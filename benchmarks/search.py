"""Launch battery-disjoint SoH architecture search."""

if __name__ == "__main__":
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from soh.architecture_search import main

    main()
