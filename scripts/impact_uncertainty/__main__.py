"""Launch the fitted study without importing its dependencies in PyMC's spawned chains."""

if __name__ == "__main__":
    from scripts.impact_uncertainty.fitted_study import main

    main()
