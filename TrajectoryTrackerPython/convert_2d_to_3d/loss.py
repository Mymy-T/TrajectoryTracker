from convert_2d_to_3d.dataset import read_batch
from convert_2d_to_3d.model import obtain_acc_endpoints
from convert_2d_to_3d.model_utils import ModelType, ClassificationModelType, mask, obtain_token_positions
from convert_2d_to_3d import settings
from enum import Enum
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Protocol


class GenericLoss(Protocol): # All losses/metrics used in other scripts must conform to this

    def forward(self, outputs: dict) -> tuple[Any, Any]: ...
    """
    Returns:
    - total_loss - key scalar loss value
    - loss_components - dictionary of loss components
    """


class AccumulationType(Enum):
    Original = 0
    FullForward = 1
    FullBackward = 2


def _build_length_mask(lengths, max_len):
    """
    - lengths is (N,)
    Returns a (N, L) boolean tensor, True at valid (non-padded) timesteps
    """
    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0) # (1, L)
    return positions < lengths.unsqueeze(-1) # (N, L) from broadcasting



class FullLoss(nn.Module, GenericLoss):

    def __init__(self, eot_imbalance_weight, loss_weights):

        super().__init__()


        if len(loss_weights) not in [3, 4]:
            raise IndexError("loss_weights must have either length 3 (no height loss) or length 4 (w/ height loss).")

        self.loss_weights = loss_weights

        self.eot_loss_fn = EOTLoss(eot_imbalance_weight)
        self.trajectory_loss_fn = TrajectoryLoss()
        self.below_ground_loss_fn = BelowGroundLoss()
        self.height_loss_fn = HeightLoss()

    
    def forward(self, outputs: dict):
        """
        Outputs Must Contain:
        - eot_logits is (N, L, 1)
        - eot_token_labels is (N, L, 1)
        - coords_refined is (N, L, 3)
        - coord_labels is (N, L, 3)
        - h_refined is (N, L, 1)
        - lengths is (N,)
        """
        # Will throw a KeyError if any of these inputs is missing
        eot_logits = outputs["eot_logits"]
        eot_labels = outputs["eot_token_labels"]
        coords_refined = outputs["coords_refined"]
        coord_labels = outputs["coord_labels"]
        h_refined = outputs["h_refined"]
        lengths = outputs["lengths"]


        eot_loss = self.eot_loss_fn(eot_logits, eot_labels, lengths)
        trajectory_loss = self.trajectory_loss_fn(coords_refined, coord_labels, lengths)
        below_ground_loss = self.below_ground_loss_fn(coords_refined, lengths)

        target_heights = coord_labels[:, :, 1].unsqueeze(-1)
        height_loss = self.height_loss_fn(h_refined, target_heights, lengths)

        total_loss = (self.loss_weights[0] * eot_loss) + (self.loss_weights[1] * trajectory_loss) + (self.loss_weights[2] * below_ground_loss)
        loss_components = {"EOT Loss": eot_loss, "Trajectory Loss": trajectory_loss, "Below Ground Loss": below_ground_loss, "Height Loss (not used/included)": height_loss}

        if len(self.loss_weights) == 4:
            total_loss += self.loss_weights[3] * height_loss
            loss_components = {"EOT Loss": eot_loss, "Trajectory Loss": trajectory_loss, "Below Ground Loss": below_ground_loss, "Height Loss": height_loss}
        

        return total_loss, loss_components


class EOTLoss(nn.Module):

    def __init__(self, imbalance_weight):
        super().__init__()
        self.imbalance_weight = imbalance_weight
    

    def forward(self, pred, target, lengths):
        """
        - pred is (N, L, 1)
        - target is (N, L, 1)
        - lengths is (N,)
        """
        pred = pred.squeeze(-1) # (N, L)
        target = target.squeeze(-1) # (N, L)
        pos_weight = torch.tensor(self.imbalance_weight, device=pred.device, dtype=pred.dtype)
        bce = F.binary_cross_entropy_with_logits(pred, target, pos_weight=pos_weight, reduction="none") # (N, L)
        mask = _build_length_mask(lengths, pred.shape[1]) # (N, L)
        return bce[mask].sum() / mask.sum().clamp(min=1)
    

class BounceTokenLoss(nn.Module, GenericLoss):

    def __init__(self, imbalance_weight):
        super().__init__()
        self.imbalance_weight = imbalance_weight
    

    def forward(self, outputs: dict):
        """
        Outputs Must Contain:
        - bounce_logits is (N, L, 1)
        - bounce_token_labels is (N, L, 1)
        - lengths is (N,)
        """
        # Will throw a KeyError if any of these inputs is missing
        bounce_logits = outputs["bounce_logits"]
        bounce_token_labels = outputs["bounce_token_labels"]
        lengths = outputs["lengths"]


        bounce_logits = bounce_logits.squeeze(-1) # (N, L)
        bounce_token_labels = bounce_token_labels.squeeze(-1) # (N, L)
        pos_weight = torch.tensor(self.imbalance_weight, device=bounce_logits.device, dtype=bounce_logits.dtype)
        bce = F.binary_cross_entropy_with_logits(bounce_logits, bounce_token_labels, pos_weight=pos_weight, reduction="none") # (N, L)
        mask = _build_length_mask(lengths, bounce_logits.shape[1]) # (N, L)

        total_loss = bce[mask].sum() / mask.sum().clamp(min=1)
        loss_components = {}

        return total_loss, loss_components
    

class FBHeightAccumulationLoss(nn.Module):

    def __init__(self):
        super().__init__()
    
    def forward(self, h_acc, h_labels, lengths, accumulation_type: AccumulationType, bounce_positions: torch.Tensor = None):
        """
        - h_acc is (N, L, 1)
        - h_labels is (N, L, 1)
        - lengths is (N,)
        - bounce_positions is (N, L, 1) if passed
        """
        sq_diffs = F.mse_loss(h_acc, h_labels, reduction="none").squeeze(-1) # (N, L)
        padding_mask = _build_length_mask(lengths, sq_diffs.shape[1]) # (N, L); True at valid steps

        if accumulation_type == AccumulationType.Original:
            mse = sq_diffs[padding_mask].sum() / padding_mask.sum().clamp(min=1)

        else:

            if bounce_positions is None:
                raise ValueError("bounce_positions must be passed if accumulation_typs is not Original")
            
            N, L = bounce_positions.shape[0], bounce_positions.shape[1]
            starts, ends = obtain_acc_endpoints(bounce_positions, lengths) # (N, L)
            positions = torch.arange(L, device=bounce_positions.device, dtype=bounce_positions.dtype).unsqueeze(0) # (1, L); zero-indexed
            positions = positions.expand(N, L)

            if accumulation_type == AccumulationType.FullForward:
                acc_mask = torch.where(positions < starts, False, True) # True if valid
            elif accumulation_type == AccumulationType.FullBackward:
                acc_mask = torch.where(positions > ends, False, True)
            
            combined_mask = padding_mask & acc_mask

            mse = sq_diffs[combined_mask].sum() / combined_mask.sum().clamp(min=1)
        
        return mse


class HeightLoss(nn.Module): # A loss for the intermediate heights within the network

    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target, lengths):
        """
        - pred & target are (N, L, 1)
        - lengths is (N,)
        """
        sq_diffs = F.mse_loss(pred, target, reduction="none").squeeze(-1) # (N, L)
        mask = _build_length_mask(lengths, sq_diffs.shape[1]) # (N, L)
        mse = sq_diffs[mask].sum() / mask.sum().clamp(min=1)
        return mse


class TrajectoryLoss(nn.Module):

    def __init__(self, return_vector=False):
        super().__init__()

        self.return_vector = return_vector


    def forward(self, coord_preds, coord_labels, lengths):
        """
        - coord_preds is (N, L, 3); either coords_refined OR coords_unrefined
        - coord_labels is (N, L, 3)
        - lengths is (N,)
        """
        sq_diffs = F.mse_loss(coord_preds, coord_labels, reduction="none") # (N, L, 3)
        per_timestep_error = torch.sum(sq_diffs, dim=-1) # (N, L) 
        mask = _build_length_mask(lengths, per_timestep_error.shape[1]) # (N, L)

        if not self.return_vector:
            mse = per_timestep_error[mask].sum() / mask.sum().clamp(min=1) # Scalar
        else:
            sse_vector = torch.where(mask, per_timestep_error, 0.0).sum(dim=-1) # (N,); mask index flattens it so dim=-1 works wrong
            denom_vector = mask.sum(dim=-1).clamp(min=1)
            mse = sse_vector / denom_vector # (N,)
        
        return mse # Scalar for most purposes, only vector of length N if corresponding arg passed


class BelowGroundLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, preds, lengths):
        """
        - pred is (N, L, 3)
        """
        y_coords = preds[:, :, 1]
        y_coords_copy = y_coords.clone()
        valid = _build_length_mask(lengths, y_coords.shape[1])
        y_coords_copy[~valid] = 0
        y_coords_copy = torch.where(y_coords_copy >= 0, 0, y_coords_copy)**2
        num_negative_y = (y_coords_copy != 0).sum().item()

        if num_negative_y == 0:
            return torch.zeros((), device=preds.device, dtype=preds.dtype)

        error = y_coords_copy.sum() / num_negative_y

        return error


# MARK: Non-Training Metrics
# Don't use these when training (may not have gradients)
class FullComponentLoss(nn.Module, GenericLoss):

    def __init__(self, model_type: ModelType):

        super().__init__()

        self.model_type = model_type

        self.fb_height_accumulation_loss_fn = FBHeightAccumulationLoss()
        self.height_loss_fn = HeightLoss()
        self.trajectory_loss_fn = TrajectoryLoss()

    
    def forward(self, outputs: dict):
        """
        Outputs Must Contain:
        - h_f is (N, L, 1)
        - h_b is (N, L, 1)
        - h is (N, L, 1)
        - h_refined is (N, L, 1)
        - coords_unrefined is (N, L, 3)
        - coords_refined is (N, L, 3)
        - coord_labels is (N, L, 3)
        - lengths is (N,)
        - bounce_positions is (N, L, 1); only needed if model type is Full

        EOT classification metrics are computed separately.
        """
        # Will throw a KeyError if any of these inputs is missing
        h_f = outputs["h_f"]
        h_b = outputs["h_b"]
        h = outputs["h"]
        h_refined = outputs["h_refined"]
        coords_unrefined = outputs["coords_unrefined"]
        coords_refined = outputs["coords_refined"]
        coord_labels = outputs["coord_labels"]
        lengths = outputs["lengths"]

        height_labels = coord_labels[:, :, 1].unsqueeze(-1)
        
        if self.model_type == ModelType.OriginalModel:
            h_f_loss = self.fb_height_accumulation_loss_fn(h_f, height_labels, lengths, AccumulationType.Original)
            h_b_loss = self.fb_height_accumulation_loss_fn(h_b, height_labels, lengths, AccumulationType.Original)

        elif self.model_type == ModelType.FullModel:
            bounce_positions = outputs["bounce_positions"]
            h_f_loss = self.fb_height_accumulation_loss_fn(h_f, height_labels, lengths, AccumulationType.FullForward, bounce_positions)
            h_b_loss = self.fb_height_accumulation_loss_fn(h_b, height_labels, lengths, AccumulationType.FullBackward, bounce_positions)

        h_loss =  self.height_loss_fn(h, height_labels, lengths)
        h_refined_loss = self.height_loss_fn(h_refined, height_labels, lengths)

        coords_unrefined_loss = self.trajectory_loss_fn(coords_unrefined, coord_labels, lengths)
        coords_refined_loss = self.trajectory_loss_fn(coords_refined, coord_labels, lengths)
        

        total_loss = coords_refined_loss
        loss_components = {"h_f": h_f_loss, "h_b": h_b_loss, "h": h_loss, "h_refined": h_refined_loss, "coords_unrefined": coords_unrefined_loss, "coords_refined": coords_refined_loss}

        return total_loss, loss_components


def compute_classification_metrics(model, data_loader, pred_offset_buffer, classification_model_type: ClassificationModelType):
    """
    - Compute accuracy, precision, recall, & F1 for classification models
    - pred_offset_buffer determines the max number of frames a prediction is off by before it gets counted wrong (|dist of pred frame - actual pred frame| <= buffer)
    """
    tp_tot = 0
    tn_tot = 0
    fp_tot = 0
    fn_tot = 0

    threshold = settings.Model().token_min_prob
    nms_radius = settings.Model().token_nms_radius

    model.eval()

    with torch.inference_mode():

        for idx, batch in enumerate(data_loader): # See return of collate_func in dataset.py to see batch contents

            model_inputs = read_batch(batch)
            lengths = model_inputs["lengths"]
            token_labels = model_inputs[f"{classification_model_type.value}_token_labels"]

            outputs = model(model_inputs)
            logits = outputs[f"{classification_model_type.value}_logits"]
            tokens = F.sigmoid(logits) # (N, L, 1)
            
            positions = obtain_token_positions(tokens, lengths, threshold, nms_radius) # (N, L, 1)
            lenient_preds = F.max_pool1d(positions.squeeze(-1).unsqueeze(1), kernel_size=2*pred_offset_buffer+1, stride=1, padding=pred_offset_buffer).squeeze(1) # max_pool1d requires channel dim; (N, L)
            lenient_preds = lenient_preds.unsqueeze(-1) # (N, L, 1)
            lenient_labels = F.max_pool1d(token_labels.squeeze(-1).unsqueeze(1), kernel_size=2*pred_offset_buffer+1, stride=1, padding=pred_offset_buffer).squeeze(1) # max_pool1d requires channel dim; (N, L)
            lenient_labels = lenient_labels.unsqueeze(-1) # (N, L, 1)

            L = positions.shape[1]

            tp = torch.sum((positions == 1) & (lenient_labels == 1))
            tn = torch.sum(mask((positions == 0) & (token_labels == 0), lengths, L))
            fp = torch.sum((positions == 1) & (lenient_labels == 0))
            fn = torch.sum((lenient_preds == 0) & (token_labels == 1))

            tp_tot += tp.item()
            tn_tot += tn.item()
            fp_tot += fp.item()
            fn_tot += fn.item()
    
    accuracy = (tp_tot + tn_tot) / (tp_tot + tn_tot + fp_tot + fn_tot)
    precision = tp_tot / (tp_tot + fp_tot)
    recall = tp_tot / (tp_tot + fn_tot)
    f1 = 2 * (precision * recall) / (precision + recall)

    return accuracy, precision, recall, f1