import argparse

from convert_2d_to_3d import settings
from convert_2d_to_3d.dataset import TrajectoryReconstructionDataset, DatasetType, collate_func
from convert_2d_to_3d.loss import FullComponentLoss
from convert_2d_to_3d.model import TrajectoryReconstructionNetwork
from convert_2d_to_3d.model_original import OriginalReconstructionNetwork
from convert_2d_to_3d.trainer import evaluate
from torch.utils.data import DataLoader

import code

def main():
    parser = argparse.ArgumentParser(description="Evaluate the loss metrics of the components of a trajectory reconstruction network.")
    parser.add_argument("--name", required=True, help="The name of the model. This should be a simple string, without extensions.")
    parser.add_argument("--model-type", required=True, choices=["full", "original"], help="Choose the model type to evaluate (a full model with bounce prediction, or the original model as in the paper).")
    parser.add_argument("--component", required=True, choices=["all", "eot", "h_f", "h_b", "h", "h_refined", "coords_unrefined"], help="Choose the component to evaluate.")
    parser.add_argument("--eval-type", required=True, choices=["avg", "example"], help="Choose avg for overall error metric; choose example to compare prediced sequence to ground truth on an example.")

    args = parser.parse_args()
    component = args.component

    if args.model_type == "full":
        model = TrajectoryReconstructionNetwork.load_trained(args.name)
    else:
        model = OriginalReconstructionNetwork.load_trained(args.name)

    loss_fn = FullComponentLoss()

    test_data = TrajectoryReconstructionDataset(DatasetType.test, noise_2d=True)
    running_on_cpu = (settings.device.type == "cpu")
    test_dataloader = DataLoader(test_data, batch_size=settings.Training().train_config.batch_size, pin_memory=(not running_on_cpu), collate_fn=collate_func)
    

    final_trajectory_loss, loss_components = evaluate(model, loss_fn, test_dataloader, valid=False, verbose=False, use_tqdm=True)
    selected_loss = 0.0

    if component == "all":
        for key, value in loss_components.items():
            print(f"{key} loss: {value:.4f}")
            
    else:
        if component == "eot":
            pass
        elif component == "h_f":
            pass
        elif component == "h_b":
            pass
        elif component == "h":
            selected_loss = loss_components["h"]
        elif component == "h_refined":
            selected_loss = loss_components["h_refined"]
        elif component == "coords_unrefined":
            selected_loss = loss_components["coords_unrefined"]
        
        print(f"{component} loss: {selected_loss:.4f}")

    # code.interact(local=locals())


def get_model_components(component: str, model):
    
    if component == "eot":
        pass
    elif component == "h_f":
        pass
    elif component == "h_b":
        pass
    elif component == "h":
        pass
    elif component == "h_refined":
        pass



if __name__ == "__main__":
    main()