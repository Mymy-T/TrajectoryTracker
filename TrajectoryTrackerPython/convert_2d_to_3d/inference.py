import argparse
from convert_2d_to_3d.dataset import collate_func, DatasetType, TrajectoryReconstructionDataset
from convert_2d_to_3d.model import TrajectoryReconstructionNetwork
from convert_2d_to_3d.paths import Paths
from convert_2d_to_3d.settings import device
from convert_2d_to_3d.trainer import read_batch
from convert_2d_to_3d.visualizer import plot_3d_trajectory
import matplotlib.pyplot as plt
import numpy as np
import os
import torch
from torch.utils.data import DataLoader

# python3 -m convert_2d_to_3d.inference --name first_trial

def main():
    parser = argparse.ArgumentParser(description="Run various types of inference.")
    parser.add_argument("--name", required=True, help="Name of the FULL model to run; don't include extensions")
    parser.add_argument("--plot", action="store_true", help="Plot the prediction and actual trajectories immediately after running concludes.")
    args = parser.parse_args()

    pred_coords, pred_eot, coord_labels, eot_labels = run_model(args.name)
    save_trajectory_3d(pred_coords, pred_eot, coord_labels, eot_labels)
    
    if args.plot:
        plot(pred_coords, pred_eot, coord_labels, eot_labels)


def run_model(model_name, inference_example: tuple = None):
    """
    model_name is just the name of the saved model folder, without any extensions or parent folders
    """

    if inference_example is None:
        data = TrajectoryReconstructionDataset(DatasetType.test, noise_2d=True)
        dataloader = DataLoader(data, collate_fn=collate_func, shuffle=False)
        example = next(iter(dataloader))
    else:
        example = inference_example

    model = TrajectoryReconstructionNetwork(saved_bounce_model_name=f"{model_name}_bm")
    saved_model_path = os.path.join(Paths().model_saves_folder, model_name, f"{model_name}.pt")
    state_dict = torch.load(saved_model_path, weights_only=True, map_location=torch.device(device))
    model.load_state_dict(state_dict)
    model.to(device)

    model.eval()

    with torch.inference_mode():
        inputs, coord_labels, eot_labels, bounce_token_labels, lengths, intrinsics, extrinsics, diameters = read_batch(example)

        pred_coords, pred_eot, pred_intermediate_heights = model(inputs, lengths, intrinsics, extrinsics, diameters) # (1, L, 3), (1, L, 1)

        pred_coords = pred_coords[0].cpu().numpy() # (L, 3)
        pred_eot = (torch.sigmoid(pred_eot[0, :, 0]) >= 0.5).float().cpu().numpy()  # (L,)
        coord_labels = coord_labels[0].cpu().numpy()
        eot_labels = eot_labels[0, :, 0].cpu().numpy()
    
    return pred_coords, pred_eot, coord_labels, eot_labels


def save_trajectory_3d(pred_coords: np.ndarray, pred_eot: np.ndarray, coord_labels: np.ndarray, eot_labels: np.ndarray):
    """
    - pred_coords and coord_labels are (L, 3)
    - pred_eot and eot_labels are (L,)
    """
    save_path = Paths().inference_trajectory_path
    np.savez(save_path, coords=pred_coords, eot=pred_eot, coord_labels=coord_labels, eot_labels=eot_labels)


def plot(pred_coords, pred_eot, coord_labels=None, eot_labels=None):

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4), subplot_kw={"projection": "3d"})

    plot_3d_trajectory(pred_coords, pred_eot, ax=ax1, color="b", label="Prediction")

    if coord_labels is not None and eot_labels is not None:
        plot_3d_trajectory(coord_labels, eot_labels, ax=ax2, color="orange", label="Actual")

        plot_3d_trajectory(coord_labels, eot_labels, ax=ax3, color="b", label="Overlay", hide_legend=True)
        plot_3d_trajectory(pred_coords, pred_eot, ax=ax3, color="orange", label="Overlay", hide_legend=True)

    plt.show()

    
if __name__ == "__main__":
    main()