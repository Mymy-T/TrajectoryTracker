from convert_2d_to_3d.data_models import BallProperties
from convert_2d_to_3d.model_utils import *
from convert_2d_to_3d.paths import Paths
from convert_2d_to_3d import settings
import os
import torch
import torch.nn.functional as F
from torch import nn


# MARK: Full Network
class TrajectoryReconstructionNetwork(nn.Module, TypedModel):

    def __init__(self, saved_bounce_model_name: str = None):
        """
        - saved_bounce_model_name is just the name of the saved bounce model folder, without any extensions; only needed during training (saved models have bounce weights)
        """
        super().__init__()


        saved_bounce_model = None

        if saved_bounce_model_name is not None:

            saved_bounce_model_path = Paths().model_path(ModelType.BounceModel, saved_bounce_model_name)

            if os.path.isfile(saved_bounce_model_path):
                saved_bounce_model = FullBounceNetwork()
                full_saved_bounce_model_state = torch.load(saved_bounce_model_path, weights_only=True, map_location=torch.device(settings.device))
                saved_bounce_model.load_state_dict(full_saved_bounce_model_state)


        self.model_type = ModelType.FullModel

        self.model_settings = settings.Model()
        self.bounce_network = saved_bounce_model.bounce_network if saved_bounce_model is not None else BounceNetwork()
        self.eot_network = EOTNetwork()
        self.height_network = HeightNetwork()
        self.refinement_network = RefinementNetwork()

        if saved_bounce_model_name is not None and saved_bounce_model is None:
            raise ValueError(f"Unable to load saved bounce network named '{saved_bounce_model_name}'.")

        self.to(dtype=settings.torch_dtype)


    @classmethod
    def load_trained(cls, name: str):
        model = cls(saved_bounce_model_name=None)
        state_dict = torch.load(Paths().model_path(ModelType.FullModel, name), weights_only=True, map_location=torch.device(settings.device))
        model.load_state_dict(state_dict)
        return model.to(settings.device)


    def forward(self, inputs: dict) -> dict: # TODO: return small subset when training if high computational cost for return everything
        """
        Inputs Must Contain:
        - x is (N, L, 2); sequence of image coords
        - lengths is (N,)
        - intrinsics is (N, 3, 3)
        - extrinsics is (N, 4, 4)
        - diameters is (N, 2); only required when settings.estimate_height_from_diameter is enabled
        - bounce_token_labels is (N, L, 1); only required when true_bounces flag is true

        Important Output Keys:
        - coords_refined is (N, L, 3)
        - eot_logits is (N, L, 1)
        - h_refined is (N, L, 1)
        """

        # Will throw a KeyError if any of these inputs is missing
        x = inputs["coord_inputs"]
        lengths = inputs["lengths"]
        intrinsics = inputs["intrinsics"]
        extrinsics = inputs["extrinsics"]

        if settings.estimate_height_from_diameter:
            diameters = inputs["diameters"]
        
        true_bounces = inputs["true_bounces"]
        bounce_token_labels = inputs["bounce_token_labels"] if true_bounces else None


        lengths = lengths.to(x.device)
        L = x.shape[1]

        c, d = obtain_ray_representation(x, intrinsics, extrinsics)
        p = obtain_intersection_representation(c, d) # (N, L, 4)

        delta_p = torch.zeros_like(p)
        delta_p[:, :-1] = p[:, 1:] - p[:, :-1] # Differencing; (N, L, 4)
        delta_p = mask(delta_p, lengths, L, remove_last_step=True) # # Zero every padded position and each sequence's own last real step (no P_t+1 for last step); (N, L, 4)

        if bounce_token_labels is None:
            bounce_input = delta_p # (N, L, 4)
            bounce_logits = self.bounce_network(bounce_input, lengths) # (N, L, 1)
            bounce_tokens = F.sigmoid(bounce_logits)
        else: # Teacher forcing; used during training, as the bounce detection network is trained separately
            bounce_tokens = bounce_token_labels # (N, L, 1)
            bounce_logits = None # Since it needs to be present in output_dict

        bounce_positions = obtain_bounce_positions(bounce_tokens, lengths, self.model_settings.bounce_token_min_prob, self.model_settings.bounce_token_nms_radius) # (N, L, 1)

        eot_input = delta_p # (N, L, 4)
        eot_logits = self.eot_network(eot_input, lengths) # (N, L, 1)
        eot_tokens = F.sigmoid(eot_logits)

        if settings.estimate_height_from_diameter:
            boundary_heights = estimate_height_from_diameters(c, d, diameters, intrinsics, lengths) # (N, 2)
        else:
            boundary_heights = torch.zeros((x.shape[0], 2), dtype=x.dtype, device=x.device) # (N, 2); the height accumulators then start from 0, as in the original formulation

        # NOTE: h_f and h_b aren't full length and their lengths aren't necessarily equal to each other either, since each is accumulated in its respective direction from the first and last bounces respectively
        h_refined, (h_f, h_b, h) = self.height_network(p, delta_p, eot_tokens, lengths, boundary_heights, bounce_positions) # (N, L, 1)

        coords_unrefined = obtain_coords_from_height(c, d, h_refined) # Find intersection of ray with height to get 3d coords; (N, L, 3)

        refinement_input = torch.cat((coords_unrefined, p), dim=-1) # (N, L, 7)
        coord_deltas = self.refinement_network(refinement_input, lengths) # (N, L, 3)

        coords_refined = coords_unrefined + coord_deltas

        output_dict = {
            "eot_logits": eot_logits,
            "eot_tokens": eot_tokens,
            "bounce_logits": bounce_logits,
            "bounce_tokens": bounce_tokens, # Will be the same as ground truth if bounce_logits is None
            "bounce_positions": bounce_positions,
            "h_f": h_f,
            "h_b": h_b,
            "h": h,
            "h_refined": h_refined,
            "coords_unrefined": coords_unrefined,
            "coords_refined": coords_refined
        }

        return output_dict

        # return final_coords, eot_logits, heights # (N, L, 3), (N, L, 1), (N, L, 1)


# MARK: Full Bounce Network
class FullBounceNetwork(nn.Module, TypedModel): # Trained separately, since it's output isn't fed directly through model (it's just for segmentation of each physical trajectory from the larger rally)

    def __init__(self):
        super().__init__()

        self.model_type = ModelType.BounceModel

        self.bounce_network = BounceNetwork()
        self.to(dtype=settings.torch_dtype)
    

    def forward(self, inputs: dict) -> dict:
        """
        Inputs Must Contain:
        x is (N, L, 2); sequence of image coords
        lengths is (N,)
        intrinsics is (N, 3, 3)
        extrinsics is (N, 4, 4)

        Important Output Keys:
        bounce_logits is (N, L, 1)
        """
        # Will throw a KeyError if any of these inputs is missing
        x = inputs["coord_inputs"]
        lengths = inputs["lengths"]
        intrinsics = inputs["intrinsics"]
        extrinsics = inputs["extrinsics"]

        lengths = lengths.to(x.device)
        L = x.shape[1]

        c, d = obtain_ray_representation(x, intrinsics, extrinsics)
        p = obtain_intersection_representation(c, d) # (N, L, 4)

        delta_p = torch.zeros_like(p)
        delta_p[:, :-1] = p[:, 1:] - p[:, :-1] # Differencing; (N, L, 4)
        delta_p = mask(delta_p, lengths, L, remove_last_step=True) # Zero every padded position and each sequence's own last real step (no P_t+1 for last step); (N, L, 4)

        bounce_logits = self.bounce_network(delta_p, lengths) # (N, L, 1)

        output_dict = {
            "bounce_logits": bounce_logits
        }
        
        return output_dict


# MARK: Bounce Network
class BounceNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm_0 = nn.LSTM(input_size=4, hidden_size=64, bidirectional=True, batch_first=True)
        self.lstm_1 = nn.LSTM(input_size=128, hidden_size=64, bidirectional=True, batch_first=True)
        self.lstm_2 = nn.LSTM(input_size=128, hidden_size=64, bidirectional=True, batch_first=True)

        fc_0 = nn.Linear(in_features=128, out_features=32)
        fc_1 = nn.Linear(in_features=32, out_features=32)
        fc_2 = nn.Linear(in_features=32, out_features=32)
        fc_3 = nn.Linear(in_features=32, out_features=1)

        self.fc_network = nn.Sequential(
            fc_0,
            nn.LeakyReLU(negative_slope=0.01),
            fc_1,
            nn.LeakyReLU(negative_slope=0.01),
            fc_2,
            nn.LeakyReLU(negative_slope=0.01),
            fc_3
        )

    def forward(self, x, lengths): # x is (N, L, 4); lengths is (N,)
        lstm_out_0 = run_lstm_with_packing(self.lstm_0, x, lengths) # (N, L, 128)
        lstm_out_1 = run_lstm_with_packing(self.lstm_1, lstm_out_0, lengths) # (N, L, 128)
        lstm_out_2 = run_lstm_with_packing(self.lstm_2, lstm_out_1, lengths) # (N, L, 128)

        bounce_logits = self.fc_network(lstm_out_0 + lstm_out_2) # (N, L, 1); add residual from lstm_0

        return bounce_logits  # (N, L, 1)


# MARK: EOT Network
class EOTNetwork(nn.Module):
    """
    - Returns logits, not probs
    """
    def __init__(self):
        super().__init__()

        self.lstm_0 = nn.LSTM(input_size=4, hidden_size=64, bidirectional=True, batch_first=True)
        self.lstm_1 = nn.LSTM(input_size=128, hidden_size=64, bidirectional=True, batch_first=True)
        self.lstm_2 = nn.LSTM(input_size=128, hidden_size=64, bidirectional=True, batch_first=True)

        fc_0 = nn.Linear(in_features=128, out_features=32)
        fc_1 = nn.Linear(in_features=32, out_features=32)
        fc_2 = nn.Linear(in_features=32, out_features=32)
        fc_3 = nn.Linear(in_features=32, out_features=1)

        self.fc_network = nn.Sequential(
            fc_0,
            nn.LeakyReLU(negative_slope=0.01),
            fc_1,
            nn.LeakyReLU(negative_slope=0.01),
            fc_2,
            nn.LeakyReLU(negative_slope=0.01),
            fc_3
        )

    def forward(self, x, lengths): # x is (N, L, 4); lengths is (N,)
        lstm_out_0 = run_lstm_with_packing(self.lstm_0, x, lengths) # (N, L, 128)
        lstm_out_1 = run_lstm_with_packing(self.lstm_1, lstm_out_0, lengths) # (N, L, 128)
        lstm_out_2 = run_lstm_with_packing(self.lstm_2, lstm_out_1, lengths) # (N, L, 128)

        logits = self.fc_network(lstm_out_0 + lstm_out_2) # (N, L, 1); add residual from lstm_0

        return logits  # (N, L, 1)
    

# MARK: Height Network
class HeightNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.estimate_height_from_diameter = settings.estimate_height_from_diameter
        self.lstm_f = HeightDeltaLSTM()
        self.lstm_b = HeightDeltaLSTM()
        self.lstm_height = HeightLSTM()

    def forward(self, p, delta_p, epsilon, lengths, boundary_heights, bounce_positions):
        """
        Inputs
        - p, delta_p are (N, L, 4)
        - epsilon is (N, L, 1)
        - lengths is (N,)
        - boundary_heights is (N, 2)
        - bounce_positions is (N, L, 1)
        """
        N, L = p.shape[0], p.shape[1]

        lstm_f_initial_heights = boundary_heights[:, 0] # Both (N,)
        lstm_b_initial_heights = boundary_heights[:, 1]

        lstm_f_input = (torch.concatenate((delta_p, epsilon), dim=-1), lstm_f_initial_heights, bounce_positions) # torch concatenate part is (N, L, 5); boundary heights is always 0 if estimate height from diameter is False
        lstm_b_input = (reverse_valid_prefix(lstm_f_input[0], lengths), lstm_b_initial_heights, reverse_valid_prefix(bounce_positions, lengths))

        h_f = self.lstm_f(*lstm_f_input) # (N, L, 1)
        h_b = self.lstm_b(*lstm_b_input) # (N, L, 1); accumulated in reversed order
        h_b = reverse_valid_prefix(h_b, lengths) # Reverse it again back to proper order

        # Blend h_f and h_b when possible to get best estimate for h
        positions = torch.arange(L, device=p.device, dtype=p.dtype).unsqueeze(0) # (1, L); zero-indexed
        positions = positions.expand(N, L) # All (N, L)
        starts, ends = obtain_acc_endpoints(bounce_positions, lengths)
        l = lengths.unsqueeze(-1).expand(N, L)

        w = torch.zeros((N, L), device=p.device, dtype=p.dtype) # Weight for h_b; weight for h_f is 1 - w
        w = torch.where(positions < starts, 1.0, w)
        denom = (ends - starts).clamp(min=1)
        w = torch.where((starts <= positions) & (positions <= ends), (positions - starts) / denom, w)
        w = torch.where((ends < positions) & (positions < l), 0.0, w)
        w = w.unsqueeze(-1) # (N, L, 1)

        h = (1 - w) * h_f + w * h_b # (N, L, 1)

        lstm_height_input = torch.concatenate((p, h), dim=-1)
        h_refined = self.lstm_height(lstm_height_input, lengths) # (N, L, 1)

        return h_refined, (h_f, h_b, h)  # All (N, L, 1)


# MARK: Height Delta LSTM
class HeightDeltaLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm_0 = nn.LSTM(input_size=6, hidden_size=64, batch_first=True)
        self.lstm_1 = nn.LSTM(input_size=64, hidden_size=64, batch_first=True)
        self.lstm_2 = nn.LSTM(input_size=64, hidden_size=64, batch_first=True)

        fc_0 = nn.Linear(in_features=64, out_features=32)
        fc_1 = nn.Linear(in_features=32, out_features=32)
        fc_2 = nn.Linear(in_features=32, out_features=32)
        fc_3 = nn.Linear(in_features=32, out_features=1)

        self.fc_network = nn.Sequential(
            fc_0,
            nn.LeakyReLU(negative_slope=0.01),
            fc_1,
            nn.LeakyReLU(negative_slope=0.01),
            fc_2,
            nn.LeakyReLU(negative_slope=0.01),
            fc_3
        )

    def forward(self, x_reduced, boundary_heights, bounce_positions=None):
        """
        - x_reduced is (N, L, 5) and contains both delta_p and epsilon
        - boundary_heights is (N,)
        - bounce_positions is (N, L, 1); passed by the Full Network, but not by the original implementation
        """
        N, L, _ = x_reduced.shape

        h = boundary_heights.unsqueeze(-1).to(x_reduced.device) # (N, 1)

        heights = []

        state_0 = None
        state_1 = None
        state_2 = None

        if bounce_positions is not None:
            start_positions = bounce_positions.argmax(dim=1) # Index of first bounce; (N, 1)

        for t in range(L):
            x_t = torch.concatenate((x_reduced[:, t, :], h), dim=-1) # (N, 6)
            x_t = x_t.unsqueeze(dim=1) # (N, 1, 6); add sequence dimension

            x_t, state_0 = self.lstm_0(x_t, state_0)
            x_t, state_1 = self.lstm_1(x_t, state_1)
            x_t, state_2 = self.lstm_2(x_t, state_2) # x_t is now (N, 1, 64)

            delta_h_t = self.fc_network(x_t) # (N, 1, 1)
            delta_h_t = delta_h_t.squeeze(1) # (N, 1)

            heights.append(h) # Assumes the initial height is boundary_heights

            if bounce_positions is not None:
                h = torch.where(start_positions <= t, h + delta_h_t, h) # Only start accumulating the heights once the first (or last if b_lstm) bounce is passed
            else:
                h = h + delta_h_t

        heights_tensor = torch.stack(heights, dim=1) # (N, L, 1)

        return heights_tensor


# MARK: Height LSTM
class HeightLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm_0 = nn.LSTM(input_size=5, hidden_size=64, bidirectional=True, batch_first=True)
        self.lstm_1 = nn.LSTM(input_size=128, hidden_size=64, bidirectional=True, batch_first=True)
        self.lstm_2 = nn.LSTM(input_size=128, hidden_size=64, bidirectional=True, batch_first=True)

        fc_0 = nn.Linear(in_features=128, out_features=32)
        fc_1 = nn.Linear(in_features=32, out_features=32)
        fc_2 = nn.Linear(in_features=32, out_features=32)
        fc_3 = nn.Linear(in_features=32, out_features=1)

        self.fc_network = nn.Sequential(
            fc_0,
            nn.LeakyReLU(negative_slope=0.01),
            fc_1,
            nn.LeakyReLU(negative_slope=0.01),
            fc_2,
            nn.LeakyReLU(negative_slope=0.01),
            fc_3
        )

    def forward(self, x, lengths): # x has shape (N, L, 5); lengths is (N,)
        lstm_out_0 = run_lstm_with_packing(self.lstm_0, x, lengths) # (N, L, 128)
        lstm_out_1 = run_lstm_with_packing(self.lstm_1, lstm_out_0, lengths) # (N, L, 128)
        lstm_out_2 = run_lstm_with_packing(self.lstm_2, lstm_out_1, lengths) # (N, L, 128)

        h_refined = self.fc_network(lstm_out_0 + lstm_out_2) # (N, L, 1); add residual from lstm_0

        return h_refined  # (N, L, 1)


# MARK: Refinement Network
class RefinementNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm_0 = nn.LSTM(input_size=7, hidden_size=64, bidirectional=True, batch_first=True)
        self.lstm_1 = nn.LSTM(input_size=128, hidden_size=64, bidirectional=True, batch_first=True)
        self.lstm_2 = nn.LSTM(input_size=128, hidden_size=64, bidirectional=True, batch_first=True)

        fc_0 = nn.Linear(in_features=128, out_features=32)
        fc_1 = nn.Linear(in_features=32, out_features=32)
        fc_2 = nn.Linear(in_features=32, out_features=32)
        fc_3 = nn.Linear(in_features=32, out_features=3)

        self.fc_network = nn.Sequential(
            fc_0,
            nn.LeakyReLU(negative_slope=0.01),
            fc_1,
            nn.LeakyReLU(negative_slope=0.01),
            fc_2,
            nn.LeakyReLU(negative_slope=0.01),
            fc_3
        )

    def forward(self, x, lengths): # x is (N, L, 7); lengths is (N,)
        lstm_out_0 = run_lstm_with_packing(self.lstm_0, x, lengths) # (N, L, 128)
        lstm_out_1 = run_lstm_with_packing(self.lstm_1, lstm_out_0, lengths) # (N, L, 128)
        lstm_out_2 = run_lstm_with_packing(self.lstm_2, lstm_out_1, lengths) # (N, L, 128)

        position_deltas = self.fc_network(lstm_out_0 + lstm_out_2) # (N, L, 3); add residual from lstm_0

        return position_deltas  # (N, L, 3)


# MARK: Helper Functions
def obtain_bounce_positions(bounce_tokens: torch.Tensor, lengths, min_threshold, nms_radius):
    """
    Essentially non-maximum suppression for bounces
    - bounce_tokens is (N, L, 1)
    - Returns bounce_positions, which is (N, L, 1); bounces are marked with 1, non-bounce with 0
    """
    L = bounce_tokens.shape[1]
    masked_bounce_tokens = mask(bounce_tokens, lengths, L).squeeze(-1) # Prevent padded probs from ruining nms; (N, L)
    local_maxes  = F.max_pool1d(masked_bounce_tokens.unsqueeze(1), kernel_size=2*nms_radius+1, stride=1, padding=nms_radius).squeeze(1) # max_pool1d requires channel dim; (N, L)
    bounce_positions = ((masked_bounce_tokens >= local_maxes) & (masked_bounce_tokens >= min_threshold)) # (N, L)
    bounce_positions = bounce_positions.unsqueeze(-1).float() # (N, L, 1)

    return bounce_positions # (N, L, 1)


def obtain_acc_endpoints(bounce_positions: torch.Tensor, lengths):
    """
    - bounce_positions is (N, L, 1)
    - lengths is (N,)

    Returns: Each contains the index of the first or last bounce for each example in batch, repeated L times
    - starts is (N, L)
    - ends is (N, L)
    """
    N, L = bounce_positions.shape[0], bounce_positions.shape[1]
    start_positions = bounce_positions.argmax(dim=1) # Is 0 if no bounces (since it always returns the index of the first largest number); (N, 1)
    end_positions = lengths.unsqueeze(-1) - 1 - reverse_valid_prefix(bounce_positions, lengths).argmax(dim=1) # Is lengths - 1 if no bounces (since the argmax always returns the index of the first largest number, which is 0 in the case of no bounces, end_position would be lengths - 1 in that case); (N, 1)

    starts = start_positions.expand(N, L)
    ends = end_positions.expand(N, L)

    return starts, ends


def estimate_height_from_diameters(c: torch.Tensor, d: torch.Tensor, diameters: torch.Tensor, intrinsics: torch.Tensor, lengths: torch.Tensor):
    """
    Inputs
    - c & d are (N, L, 3)
    - diameters is (N, 2); first and last for each trajectory; in pixels, conversion auto handled by fx and fy
    - intrinsics is (N, 3, 3)

    Returns
    - h, which is (N, 2), and contains estimated initial and final heights for each trajectory
    """

    N, L, D = c.shape

    true_diameter = 2 * BallProperties().R

    fx = intrinsics[:, 0, 0].unsqueeze(-1)  # All (N, 1)
    fy = intrinsics[:, 1, 1].unsqueeze(-1)
    f = (fx + fy) / 2

    s = (f * true_diameter) / diameters # (N, 2)

    end_indices = (lengths - 1).view(N, 1, 1).expand(N, 1, D)

    c_first = c[:, 0, :] # All (N, 3)
    d_first = d[:, 0, :]
    c_last = torch.gather(c, dim=1, index=end_indices).squeeze(1)
    d_last = torch.gather(d, dim=1, index=end_indices).squeeze(1)

    s_first = s[:, 0].unsqueeze(-1) # Both (N, 1)
    s_last = s[:, -1].unsqueeze(-1)

    first_coords = c_first + d_first * s_first # Both (N, 3)
    last_coords = c_last + d_last * s_last

    h_first = first_coords[:, 1] # Both (N,)
    h_last = last_coords[:, 1]
    h = torch.stack((h_first, h_last), dim=-1) # (N, 2)

    return h # (N, 2)
