from convert_2d_to_3d.model import EOTNetwork, HeightDeltaLSTM, HeightLSTM, RefinementNetwork
from convert_2d_to_3d.model_utils import *
from convert_2d_to_3d.paths import Paths
from convert_2d_to_3d import settings
import torch
import torch.nn.functional as F
from torch import nn


# MARK: Full Network
class OriginalReconstructionNetwork(nn.Module, TypedModel):

    def __init__(self):
        super().__init__()

        self.model_type = ModelType.OriginalModel


        self.model_settings = settings.Model()
        self.eot_network = EOTNetwork()
        self.height_network = HeightNetwork()
        self.refinement_network = RefinementNetwork()

        self.to(dtype=settings.torch_dtype)


    @classmethod
    def load_trained(cls, name: str):
        model = cls()
        state_dict = torch.load(Paths().model_path(ModelType.OriginalModel, name), weights_only=True, map_location=torch.device(settings.device))
        model.load_state_dict(state_dict)
        return model.to(settings.device)
        

    def forward(self, inputs: dict) -> dict:
        """
        Inputs Must Contain:
        - x is (N, L, 2); sequence of image coords
        - lengths is (N,)
        - intrinsics is (N, 3, 3)
        - extrinsics is (N, 4, 4)
        - coord_labels is (N, L, 3) - used only to obtain boundary heights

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
        coord_labels = inputs["coord_labels"]


        lengths = lengths.to(x.device)
        L = x.shape[1]

        c, d = obtain_ray_representation(x, intrinsics, extrinsics)
        p = obtain_intersection_representation(c, d) # (N, L, 4)

        delta_p = torch.zeros_like(p)
        delta_p[:, :-1] = p[:, 1:] - p[:, :-1] # Differencing; (N, L, 4)
        delta_p = mask(delta_p, lengths, L, remove_last_step=True) # # Zero every padded position and each sequence's own last real step (no P_t+1 for last step); (N, L, 4)

        eot_input = delta_p # (N, L, 4)
        eot_logits = self.eot_network(eot_input, lengths) # (N, L, 1)
        eot_tokens = F.sigmoid(eot_logits)

        boundary_heights = boundary_heights_from_labels(coord_labels, lengths)
        h_refined, (h_f, h_b, h) = self.height_network(p, delta_p, eot_tokens, lengths, boundary_heights) # All (N, L, 1)

        coords_unrefined = obtain_coords_from_height(c, d, h_refined) # Find intersection of ray with height to get 3d coords; (N, L, 3)

        refinement_input = torch.cat((coords_unrefined, p), dim=-1) # (N, L, 7)
        coord_deltas = self.refinement_network(refinement_input, lengths) # (N, L, 3)

        coords_refined = coords_unrefined + coord_deltas # Main output

        output_dict = {
            "eot_logits": eot_logits,
            "eot_tokens": eot_tokens,
            "h_f": h_f,
            "h_b": h_b,
            "h": h,
            "h_refined": h_refined,
            "coords_unrefined": coords_unrefined,
            "coords_refined": coords_refined
        }

        return output_dict
        # return final_coords, eot_logits, heights # (N, L, 3), (N, L, 1), (N, L, 1)
    

# MARK: Height Network
class HeightNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm_f = HeightDeltaLSTM()
        self.lstm_b = HeightDeltaLSTM()
        self.lstm_height = HeightLSTM()

    def forward(self, p, delta_p, epsilon, lengths, boundary_heights):
        """
        Inputs
        - p, delta_p are (N, L, 4)
        - epsilon is (N, L, 1)
        - lengths is (N,)
        - boundary_heights is (N, 2)

        Returns
        - h_refined, which is (N, L, 1) and a first estimate of the height
        """
        N, L = p.shape[0], p.shape[1]

        lstm_f_initial_heights = boundary_heights[:, 0] # Both (N,)
        lstm_b_initial_heights = boundary_heights[:, 1]

        lstm_f_input = (torch.concatenate((delta_p, epsilon), dim=-1), lstm_f_initial_heights) # torch concatenate part is (N, L, 5)
        lstm_b_input = (reverse_valid_prefix(lstm_f_input[0], lengths), lstm_b_initial_heights)

        h_f = self.lstm_f(*lstm_f_input) # (N, L, 1)
        h_b = self.lstm_b(*lstm_b_input) # (N, L, 1); accumulated in reversed order
        h_b = reverse_valid_prefix(h_b, lengths) # Reverse it again back to proper order

        positions = torch.arange(L, device=p.device, dtype=p.dtype).unsqueeze(0) # (1, L); zero-indexed
        positions = positions.expand(N, L) # All (N, L)
        l = lengths.unsqueeze(-1).expand(N, L)
        w = positions / (l - 1).clamp(min=1)

        w = w.unsqueeze(-1) # (N, L, 1)
        h = (1 - w) * h_f + w * h_b # (N, L, 1)

        lstm_height_input = torch.concatenate((p, h), dim=-1)
        h_refined = self.lstm_height(lstm_height_input, lengths) # (N, L, 1)

        return h_refined, (h_f, h_b, h)  # All (N, L, 1); the tuple is used when evaluating this specific height components


def boundary_heights_from_labels(coord_labels, lengths):
    """
    coord_labels is (N, L, 3)
    lengths is (N,)

    Returns:
    boundary_height - (N, 2)
    """
    start_heights = coord_labels[:, 0, 1] # (N,)
    N = coord_labels.shape[0]
    D = coord_labels.shape[2]
    end_indices = (lengths - 1).view(N, 1, 1).expand(N, 1, D)
    coord_labels_last = torch.gather(coord_labels, dim=1, index=end_indices).squeeze(1) # (N, D)
    end_heights = coord_labels_last[:, 1] # (N,)
    boundary_heights = torch.stack((start_heights, end_heights), dim=-1)

    return boundary_heights