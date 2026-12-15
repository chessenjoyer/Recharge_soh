"""Train the released ReCharge models and calculate RMSE and MAPE."""

if __name__ == "__main__":
    # Support both python benchmarks/refit.py and python -m benchmarks.refit.
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from soh.release.refit import main

    main()
