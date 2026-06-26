from src.pipeline import TrainingPipeline


def main() -> None:
    """
    Entry point for running the complete training pipeline.
    """
    pipeline = TrainingPipeline()
    metrics = pipeline.run_pipeline()

    print("\nTraining completed successfully.")
    print("\nFinal Metrics:")
    print(metrics)


if __name__ == "__main__":
    main()