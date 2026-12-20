import argparse
from convert_2d_to_3d.model import TrajectoryReconstructionNetwork, FullBounceNetwork
from convert_2d_to_3d.model_original import OriginalReconstructionNetwork
from convert_2d_to_3d import settings
from convert_2d_to_3d.trainer import train_and_evaluate
def main():

    parser = argparse.ArgumentParser(description="Start/resume training a model.")
    parser.add_argument("--name", required=True, help="The name of the model, without extensions.")
    parser.add_argument("--type", required=True, choices=["full", "bounce", "original"], help="Specify type of model to train.")
    parser.add_argument("--bounce-name", help="Required ONLY WHEN --type full is passed. Without extensions.")
    parser.add_argument("--resuming", action="store_true", help="Whether or not this training session should resume a halfway-trained model.")
    parser.add_argument("--maxtime", type=int, help="Max time before training will stop (in SECONDS). No time limit if not provided.")
    parser.add_argument("--maxcheckpoints", type=int, help="Max checkpoints of models to save before the worst performing one will be deleted upon completion of a training loop step. No limit if not provided.")

    args = parser.parse_args()

    if args.type == "full" and args.bounce_name is None:
        parser.error("--bounce-name is required when --type is full.")
    if args.type != "full" and args.bounce_name is not None:
        parser.error(f"--bounce-name only applies to --type full, not --type {args.type}.")

    device = settings.device

    name = args.name

    if args.type == "full":
        model = TrajectoryReconstructionNetwork(saved_bounce_model_name=args.bounce_name)
    elif args.type == "bounce":
        model = FullBounceNetwork()
    elif args.type == "original":
        model = OriginalReconstructionNetwork()

    model.to(device)

    train_config = settings.Training().train_config
    train_config.name = name
    train_config.resuming = args.resuming
    train_config.max_train_seconds = args.maxtime
    train_config.max_checkpoints = args.maxcheckpoints

    result = train_and_evaluate(model=model, train_config=train_config, verbose=True)
    if result is None:
        print("Training paused before completion (time budget reached). Re-run with the same model name and resuming=True to continue.")
    else:
        test_loss, test_loss_components = result
        print(f"Training completed successfully! Final stats:")
        print(f"Test Loss: {test_loss:.4f}")
        for key, value in test_loss_components.items():
            print(f"{key} Component: {value:.4f}")

if __name__ == "__main__":
    main()