from convert_2d_to_3d.checkpointing import CheckpointManager, ResumeCheckpointManager, LossLog
from convert_2d_to_3d.data_models import TrainingConfig
from convert_2d_to_3d.dataset import TrajectoryReconstructionDataset, DatasetType, collate_func
from convert_2d_to_3d.loss import FullLoss, BounceTokenLoss, GenericLoss
from convert_2d_to_3d.model import FullBounceNetwork, ModelType, TypedModel, obtain_bounce_positions
from convert_2d_to_3d.model_utils import mask
from convert_2d_to_3d.paths import Paths
from convert_2d_to_3d import settings
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

device = settings.device


def train_and_evaluate(model: TypedModel, train_config: TrainingConfig, verbose):

    lr = train_config.lr
    batch_size = train_config.batch_size
    max_epochs = train_config.max_epochs
    name = train_config.name
    resuming = train_config.resuming
    eot_imbalance_weight = train_config.eot_imbalance_weight
    bounce_token_imbalance_weight = train_config.bounce_token_imbalance_weight
    loss_component_weights = train_config.loss_component_weights
    max_train_seconds = train_config.max_train_seconds
    max_checkpoints = train_config.max_checkpoints
    train_dataset = train_config.custom_train_dataset # Make a new ddataset based on current saved data if this is None
    valid_dataset = train_config.custom_valid_dataset
    test_dataset = train_config.custom_test_dataset


    # MARK: Training Setup
    paths = Paths()

    log_path = paths.log_folder(model.model_type, name)
    model_save_folder = paths.model_folder(model.model_type, name)

    if not os.path.exists(log_path):
        os.mkdir(log_path)
    else:
        if not resuming:
            raise ValueError(f"A run with the same log name ({name}) has already been saved. Please either delete the previous run, rename this run, or set <resuming> to true.")
        else:
            print(f"Resuming a previous run ({name})...")

    writer = SummaryWriter(log_dir=log_path)
    
    checkpoints_folder = os.path.join(model_save_folder, "checkpoints")
    if not os.path.exists(model_save_folder):
        # Base path is model_saves/<model type>/name/; inside, there is a "checkpoints" folder to save all model checkpoints, and a model save file for the best model from the "checkpoints" folder
        os.mkdir(model_save_folder)
        os.mkdir(checkpoints_folder)
    else:
        if not resuming:
            raise ValueError(f"A model with the same name ({name}) has already been saved. Please either delete the previous run, rename this run, or set <resuming> to true.")
        else:
            print(f"Resuming a previous run ({name})...")
    
    resume_checkpoint_path = os.path.join(model_save_folder, "resume_checkpoint.pt") # Saved inside models/name/
    resume_manager = ResumeCheckpointManager(resume_checkpoint_path)

    # Datasets
    train_data = train_dataset if train_dataset is not None else TrajectoryReconstructionDataset(DatasetType.train, noise_2d=True)
    valid_data = valid_dataset if valid_dataset is not None else TrajectoryReconstructionDataset(DatasetType.valid, noise_2d=True)
    test_data = test_dataset if test_dataset is not None else TrajectoryReconstructionDataset(DatasetType.test, noise_2d=True)

    data_generator = torch.Generator() # Custom generator allows for saving train dataloader state
    sampler = RandomSampler(train_data, generator=data_generator)

    running_on_cpu = (device.type == "cpu") # Pin memory if a gpu is present; this prevents allocated tensors from being moved to disk, speeding up how fast the tensors can be forwarded to the gpu
    train_dataloader = DataLoader(train_data, batch_size=batch_size, sampler=sampler, pin_memory=(not running_on_cpu), collate_fn=collate_func) # Use custom sampler
    valid_dataloader = DataLoader(valid_data, batch_size=batch_size, pin_memory=(not running_on_cpu), collate_fn=collate_func)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, pin_memory=(not running_on_cpu), collate_fn=collate_func)

    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if model.model_type == ModelType.FullModel or model.model_type == ModelType.OriginalModel: # TODO: Find imbalance weights for each individual classification loss
        loss_fn = FullLoss(eot_imbalance_weight=eot_imbalance_weight, loss_weights=loss_component_weights)

    elif model.model_type == ModelType.BounceModel:
        loss_fn = BounceTokenLoss(imbalance_weight=bounce_token_imbalance_weight)

    loss_log = LossLog(0, {})

    # MARK: Training
    start_epoch = 1
    checkpoint_manager = CheckpointManager(checkpoints_folder, max_checkpoints) # Tracks/saves best_model_metrics (loss, epoch)

    # Only used in _train_epoch
    resume_batch_idx = 0

    if resuming:
        resume_state = resume_manager.load(model, optimizer)
        checkpoint_manager.best_model_metrics = resume_state["best_model_metrics"]
        start_epoch = resume_state["start_epoch"]
        resume_batch_idx = resume_state["resume_batch_idx"]
        loss_log = resume_state["loss_info"]
    
    training_start_time = time.monotonic()

    for epoch in range(start_epoch, max_epochs + 1):
        data_generator.manual_seed(0 + epoch)

        best_model_metrics = checkpoint_manager.best_model_metrics if checkpoint_manager is not None else None
        train_loss, train_loss_components, time_limit_reached = _train_epoch(model, optimizer, loss_fn, train_dataloader, epoch, resume_batch_idx, loss_log, resume_manager, verbose, best_model_metrics, max_train_seconds, training_start_time)

        # Reset back to initial state, resuming has been completed; everything should run normally again
        resume_batch_idx = 0
        loss_log.total_loss = 0.0
        for key in loss_log.loss_components.keys():
            loss_log.loss_components[key] = 0.0

        if time_limit_reached:
            # Training is paused, not complete: skip validation, model selection, and finalization for this partial epoch; resume later using resume_checkpoint.pt
            writer.flush()
            writer.close()
            return None

        valid_loss, valid_loss_components = evaluate(model, loss_fn, valid_dataloader, valid=True, verbose=verbose)

        # Selection of the saved best checkpoint models
        checkpoint_manager.update(model, epoch, valid_loss, valid_loss_components)

        # Logging
        writer.add_scalars(main_tag="Total Loss", tag_scalar_dict={"Train": train_loss, "Valid": valid_loss}, global_step=epoch)
        for key in train_loss_components.keys(): # NOTE: train and valid loss components have the same keys since they're from the same loss_fn
            writer.add_scalars(main_tag=key, tag_scalar_dict={"Train": train_loss_components[key], "Valid": valid_loss_components[key]}, global_step=epoch)

        writer.flush()

    # MARK: Post Training
    checkpoint_manager.save_final_checkpoint_stats() # csv file in the checkpoints folder
    best_model_path = checkpoint_manager.best_checkpoint_path()

    # Load the best model and save it for easy access
    model_state = torch.load(best_model_path, weights_only=True, map_location=device)
    model.load_state_dict(model_state)
    model_save_name = name + ".pt"
    torch.save(model.state_dict(), os.path.join(model_save_folder, model_save_name)) # name.pt within final save models/name/

    test_loss, test_loss_components = evaluate(model, loss_fn, test_dataloader, valid=False, verbose=verbose)

    writer.add_scalars(main_tag="Total Loss", tag_scalar_dict={"Test": test_loss}, global_step=1) 
    for key, value in test_loss_components.items():
        writer.add_scalars(main_tag=key, tag_scalar_dict={"Test": value}, global_step=1)

    writer.flush()
    writer.close()

    resume_manager.delete()

    return test_loss, test_loss_components
    

# MARK: Train Epoch
def _train_epoch(model: TypedModel, optimizer, loss_fn: GenericLoss, train_loader, epoch, resume_batch_idx, loss_log, resume_manager, verbose, best_model_metrics, max_train_seconds, training_start_time): # best_model_metrics passed in for only purpose of saving to resume_checkpoint
    model.train()
    optimizer.zero_grad()
    num_batches = len(train_loader)
    time_limit_reached = False

    for idx, batch in enumerate(train_loader): # See return of collate_func in dataset.py to see batch contents

        if idx < resume_batch_idx:
            continue

        model_inputs = read_batch(batch)
        model_inputs["true_bounces"] = False

        outputs = model(model_inputs)

        # Include ground truth for losses
        outputs["eot_labels"] = model_inputs["eot_labels"]
        outputs["bounce_token_labels"] = model_inputs["bounce_token_labels"]
        outputs["coord_labels"] = model_inputs["coord_labels"]
        outputs["lengths"] = model_inputs["lengths"]
        
        loss, computed_loss_components = loss_fn(outputs)
        
        # inputs, coord_labels, eot_labels, bounce_token_labels, lengths, intrinsics, extrinsics, diameters = read_batch(batch)

        
        # if model.model_type == ModelType.FullModel:

        #     pred_coords, pred_eot, pred_intermediate_heights = model(inputs, lengths, intrinsics, extrinsics, diameters, bounce_token_labels) # (N, L, 3), (N, L, 1), (N, L, 1); teacher forcing for bounce_tokens during training
        #     loss, computed_loss_components = loss_fn(pred_coords, pred_eot, pred_intermediate_heights, coord_labels, eot_labels, lengths)

        # elif model.model_type == ModelType.BounceModel:
            
        #     pred_bounce_logits = model(inputs, lengths, intrinsics, extrinsics) # (N, L, 1)
        #     loss, computed_loss_components = loss_fn(pred_bounce_logits, bounce_token_labels, lengths)
        
        # elif model.model_type == ModelType.OriginalModel:

        #     pred_coords, pred_eot, pred_intermediate_heights = model(inputs, lengths, intrinsics, extrinsics, coord_labels) # (N, L, 3), (N, L, 1), (N, L, 1)
        #     loss, computed_loss_components = loss_fn(pred_coords, pred_eot, pred_intermediate_heights, coord_labels, eot_labels, lengths)

        loss.backward()

        loss_log.total_loss += loss.item() # Aggregates losses for logging
        for key, value in computed_loss_components.items():
            loss_log.loss_components[key] = loss_log.loss_components.get(key, 0.0) + value.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=30.0)
        optimizer.step()
        optimizer.zero_grad()

        resume_manager.save(model, optimizer, epoch, idx + 1, loss_log, best_model_metrics) # Resume on next batch

        if max_train_seconds is not None and (time.monotonic() - training_start_time) >= max_train_seconds:

            print(f"Time budget of {max_train_seconds}s reached after finishing batch {idx + 1} of epoch {epoch}; pausing training. Resume later with resuming=True.")

            time_limit_reached = True
        

        if verbose:
            print(f"Epoch {epoch}; avg loss for batch {idx + 1}: {loss.item():.8f}\tGradient Norm: {grad_norm:.4f}")
        

        if time_limit_reached:
            break
    
    if num_batches == 0:
        raise RuntimeError("There is no training data.")
    
    avg_loss = loss_log.total_loss / num_batches
    avg_component_losses = {key: value / num_batches for key, value in loss_log.loss_components.items()}


    if not time_limit_reached:
        if verbose:
            print(f"Avg loss for epoch {epoch}: {avg_loss:.8f}") # Epoch is indexed from 1
            print("------------------------------------------------")

    return avg_loss, avg_component_losses, time_limit_reached # avg_loss unused if time_limit_reached
    

# MARK: Evaluate
def evaluate(model: TypedModel, loss_fn: GenericLoss, data_loader, valid, true_bounces=False, verbose=True, use_tqdm=False):

    model.eval()
    num_batches = len(data_loader)

    if verbose:
        print("Starting Evaluation...")

    with torch.inference_mode():

        total_loss = 0
        loss_components = {}

        loader_object = tqdm(data_loader, desc="Evaluating") if use_tqdm else data_loader

        for idx, batch in enumerate(loader_object): # See return of collate_func in dataset.py to see batch contents

            # coord_inputs, coord_labels, eot_labels, bounce_token_labels, lengths, intrinsics, extrinsics, diameters = read_batch(batch)

            model_inputs = read_batch(batch)
            model_inputs["true_bounces"] = true_bounces

            outputs = model(model_inputs)

            # Include ground truth for losses
            outputs["eot_labels"] = model_inputs["eot_labels"]
            outputs["bounce_token_labels"] = model_inputs["bounce_token_labels"]
            outputs["coord_labels"] = model_inputs["coord_labels"]
            outputs["lengths"] = model_inputs["lengths"]
            
            loss, computed_loss_components = loss_fn(outputs)

            # if model.model_type == ModelType.FullModel:

            #     if true_bounces:
            #         pred_coords, pred_eot, pred_intermediate_heights = model(inputs, lengths, intrinsics, extrinsics, diameters, bounce_token_labels) # (N, L, 3), (N, L, 1)
            #     else:
            #         pred_coords, pred_eot, pred_intermediate_heights = model(inputs, lengths, intrinsics, extrinsics, diameters) # (N, L, 3), (N, L, 1)

            #     loss, computed_loss_components = loss_fn(pred_coords, pred_eot, pred_intermediate_heights, coord_labels, eot_labels, lengths)

            # elif model.model_type == ModelType.BounceModel:
                
            #     pred_bounce_logits = model(inputs, lengths, intrinsics, extrinsics) # (N, L, 1)
            #     loss, computed_loss_components = loss_fn(pred_bounce_logits, bounce_token_labels, lengths)

            # elif model.model_type == ModelType.OriginalModel:

            #     pred_coords, pred_eot, pred_intermediate_heights = model(inputs, lengths, intrinsics, extrinsics, coord_labels) # (N, L, 3), (N, L, 1), (N, L, 1)
            #     loss, computed_loss_components = loss_fn(pred_coords, pred_eot, pred_intermediate_heights, coord_labels, eot_labels, lengths)

            total_loss += loss.item()
            for key, value in computed_loss_components.items():
                loss_components[key] = loss_components.get(key, 0) + value.item()

            if verbose:
                print(f"Avg loss for batch {idx + 1}: {loss.item():.8f}")

        if num_batches == 0 and valid == True:
            raise RuntimeError("There is no validation data.")
        elif num_batches == 0 and valid == False:
            raise RuntimeError("There is no test data.")
        
        avg_loss = total_loss / num_batches
        avg_component_losses = {key: value / num_batches for key, value in loss_components.items()}

        if verbose:
            if valid:
                name = "validation"
            else:
                name = "test"
            print(f"Avg {name} loss: {avg_loss:.8f}")
            for key, value in avg_component_losses.items():
                print(f"Avg {name} {key}: {value:.8f}") # key contains both loss component name and "loss"
        
        return avg_loss, avg_component_losses


def compute_classification_metrics(model: FullBounceNetwork, data_loader, pred_offset_buffer):
    """
    - Compute accuracy, precision, recall, & F1 for classification models
    - pred_offset_buffer determines the max number of frames a prediction is off by before it gets counted wrong (|dist of pred frame - actual pred frame| <= buffer)
    """
    tp_tot = 0
    tn_tot = 0
    fp_tot = 0
    fn_tot = 0

    threshold = settings.Model().bounce_token_min_prob
    nms_radius = settings.Model().bounce_token_nms_radius

    model.eval()

    with torch.inference_mode():

        for idx, batch in enumerate(data_loader): # See return of collate_func in dataset.py to see batch contents

            model_inputs = read_batch(batch)
            lengths = model_inputs["lengths"]
            bounce_token_labels = model_inputs["bounce_token_labels"]

            outputs = model(model_inputs)
            bounce_logits = outputs["bounce_logits"]
            bounce_tokens = F.sigmoid(bounce_logits) # (N, L, 1)

            bounce_positions = obtain_bounce_positions(bounce_tokens, lengths, threshold, nms_radius) # (N, L, 1)
            lenient_preds = F.max_pool1d(bounce_positions.squeeze(-1).unsqueeze(1), kernel_size=2*pred_offset_buffer+1, stride=1, padding=pred_offset_buffer).squeeze(1) # max_pool1d requires channel dim; (N, L)
            lenient_preds = lenient_preds.unsqueeze(-1) # (N, L, 1)
            lenient_labels = F.max_pool1d(bounce_token_labels.squeeze(-1).unsqueeze(1), kernel_size=2*pred_offset_buffer+1, stride=1, padding=pred_offset_buffer).squeeze(1) # max_pool1d requires channel dim; (N, L)
            lenient_labels = lenient_labels.unsqueeze(-1) # (N, L, 1)

            L = bounce_positions.shape[1]

            tp = torch.sum((bounce_positions == 1) & (lenient_labels == 1))
            tn = torch.sum(mask((bounce_positions == 0) & (bounce_token_labels == 0), lengths, L))
            fp = torch.sum((bounce_positions == 1) & (lenient_labels == 0))
            fn = torch.sum((lenient_preds == 0) & (bounce_token_labels == 1))

            tp_tot += tp.item()
            tn_tot += tn.item()
            fp_tot += fp.item()
            fn_tot += fn.item()
    
    accuracy = (tp_tot + tn_tot) / (tp_tot + tn_tot + fp_tot + fn_tot)
    precision = tp_tot / (tp_tot + fp_tot)
    recall = tp_tot / (tp_tot + fn_tot)
    f1 = 2 * (precision * recall) / (precision + recall)

    return accuracy, precision, recall, f1


def read_batch(batch):
    coord_inputs = batch[0].to(device) # (N, L, 2)
    coord_labels = batch[1].to(device) # (N, L, 3)
    eot_labels = batch[2].to(device) # (N, L, 1)
    bounce_token_labels = batch[3].to(device) # (N, L, 1)
    lengths = batch[4].to(device) # (N,)
    intrinsics = batch[5].to(device) # (N, 3, 3)
    extrinsics = batch[6].to(device) # (N, 4, 4)
    diameters = batch[7].to(device) # (N, 2)

    output_dict = {
        "coord_inputs": coord_inputs,
        "coord_labels": coord_labels,
        "eot_labels": eot_labels,
        "bounce_token_labels": bounce_token_labels,
        "lengths": lengths,
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
        "diameters": diameters
    }

    return output_dict
    # return coord_inputs, coord_labels, eot_labels, bounce_token_labels, lengths, intrinsics, extrinsics, diameters