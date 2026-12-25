import argparse
from convert_2d_to_3d import settings
from convert_2d_to_3d.dataset import TrajectoryReconstructionDataset, DatasetType, collate_func, read_batch
from convert_2d_to_3d.loss import FullComponentLoss, compute_classification_metrics
from convert_2d_to_3d.model import TrajectoryReconstructionNetwork
from convert_2d_to_3d.model_original import OriginalReconstructionNetwork
from convert_2d_to_3d.model_utils import ClassificationModelType
from convert_2d_to_3d.trainer import evaluate
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

import code

def main():
    parser = argparse.ArgumentParser(description="Evaluate the loss metrics of the components of a trajectory reconstruction network.")
    parser.add_argument("--name", required=True, help="The name of the model. This should be a simple string, without extensions.")
    parser.add_argument("--model-type", required=True, choices=["full", "original"], help="Choose the model type to evaluate (a full model with bounce prediction, or the original model as in the paper).")
    parser.add_argument("--component", required=True, choices=["all", "eot", "h_f", "h_b", "h", "h_refined", "coords_unrefined"], help="Choose the component to evaluate.")
    parser.add_argument("--eval-type", required=True, choices=["avg", "example"], help="Choose avg for overall error metric; choose example to compare prediced sequence to ground truth on an example.")
    parser.add_argument("--dataset", default="valid", choices=["valid", "test"], help="The dataset split to evaluate on.")

    args = parser.parse_args()
    component = args.component

    if args.model_type == "full":
        model = TrajectoryReconstructionNetwork.load_trained(args.name)
    else:
        model = OriginalReconstructionNetwork.load_trained(args.name)

    loss_fn = FullComponentLoss(model.model_type)

    data = TrajectoryReconstructionDataset(DatasetType(args.dataset), noise_2d=True)
    running_on_cpu = (settings.device.type == "cpu")

    if args.eval_type == "avg":

        data_loader = DataLoader(data, batch_size=settings.Training().train_config.batch_size, pin_memory=(not running_on_cpu), collate_fn=collate_func)

        if component == "all":
            
            print("EOT STATS")
            print_eot_classification_metrics(model, data_loader)
            print("\n")
            print("OTHER NETWORK STATS")
            _, loss_components = evaluate(model, loss_fn, data_loader, valid=(args.dataset == "valid"), verbose=False, use_tqdm=False)
            for key, value in loss_components.items():
                print(f"{key} loss: {value:.4f}\n")

        elif component == "eot":
            print_eot_classification_metrics(model, data_loader)

        else:
            _, loss_components = evaluate(model, loss_fn, data_loader, valid=(args.dataset == "valid"), verbose=False, use_tqdm=True)
            selected_loss = loss_components.get(component, 0.0)
            
            print(f"{component} loss: {selected_loss:.4f}")
        
    elif args.eval_type == "example":

        data_loader = DataLoader(data, batch_size=1, pin_memory=(not running_on_cpu), collate_fn=collate_func)

        model.eval()

        batch = next(iter(data_loader))
        model_inputs = read_batch(batch)
        model_inputs["true_bounces"] = False

        outputs = model(model_inputs)

        if component == "eot":
            output = outputs["eot_tokens"].squeeze(0).squeeze(-1) # (L,)
            labels = model_inputs["eot_token_labels"].squeeze(0).squeeze(-1)
        elif component == "h_f":
            output = outputs["h_f"].squeeze(0).squeeze(-1) # (L,)
            labels = model_inputs["coord_labels"][0, :, 1]
        elif component == "h_b":
            output = outputs["h_b"].squeeze(0).squeeze(-1) # (L,)
            labels = model_inputs["coord_labels"][0, :, 1]
        elif component == "h":
            output = outputs["h"].squeeze(0).squeeze(-1) # (L,)
            labels = model_inputs["coord_labels"][0, :, 1]
        elif component == "h_refined":
            output = outputs["h_refined"].squeeze(0).squeeze(-1) # (L,)
            labels = model_inputs["coord_labels"][0, :, 1]
        elif component == "coords_unrefined":
            output = outputs["coords_unrefined"].squeeze(0) # (L, 3)
            labels = model_inputs["coord_labels"].squeeze(0)

        L = output.shape[0]
        sequence = torch.arange(1, L+1)

        if component == "coords_unrefined":
            pass # TODO: 3 subplots
        else:
            plt.scatter(sequence.cpu().detach().numpy(), output.cpu().detach().numpy(), c="blue", label="Predictions")
            plt.scatter(sequence.cpu().detach().numpy(), labels.cpu().detach().numpy(), c="green", label="Labels")
            plt.xlabel("Frame #")
            plt.ylabel(component)
            plt.legend()

        plt.show()
        print(output)

    # code.interact(local=locals())

# TODO: (not required) optimize this to eval only once and recompute metrics for each buffer using the eval stats
def print_eot_classification_metrics(model, dataloader, buffer_values=[0, 1, 2]):
    for buffer in buffer_values:
        accuracy, precision, recall, f1 = compute_classification_metrics(model, dataloader, buffer, ClassificationModelType.EOTNetwork)

        print(f"Buffer = {buffer}")
        print(f"Accuracy: {100 * accuracy:.4f}%")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1: {f1:.4f}\n")


if __name__ == "__main__":
    main()