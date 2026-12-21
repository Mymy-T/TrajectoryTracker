from convert_2d_to_3d.settings import SyntheticDataGeneration
import os

class Paths:
    def __init__(self):

        data_gen_settings = SyntheticDataGeneration()
        camera_perspective_name = data_gen_settings.camera_perspective_name

        base_folder = os.path.dirname(os.path.abspath(__file__)) # paths.py should be on same level as other files

        base_raw_data_folder = os.path.join(base_folder, "raw_data") # Simulated trajectories at the simulation timestep; camera independent; separate data is kept for each camera perspective mode, as all derivatives (processed, datasets) can be quickly/easily re-derived from it
        self.raw_data_folder = os.path.join(base_raw_data_folder, camera_perspective_name)

        self.processed_data_folder = os.path.join(base_folder, "processed_data") # Resampled to the target frame rate and projected through a camera
        self.dataset_csv_folder = os.path.join(base_folder, "datasets")

        intrinsics_folder = os.path.join(base_folder, "intrinsics")
        self.base_intrinsics_path = os.path.join(intrinsics_folder, f"{camera_perspective_name}_intrinsics.json") # intrinsics being saved as json is artifact from exporting intrinsics from iPhone camera

        extrinsics_folder = os.path.join(base_folder, "extrinsics")
        self.base_extrinsics_path = os.path.join(extrinsics_folder, f"{camera_perspective_name}_extrinsics.npy")


        camera_calibration_folder = os.path.join(base_folder, "cam_calibration")
        # self.keypoints_folder = os.path.join(base_folder, "cam_calibration")
        self.sample_image_path = os.path.join(camera_calibration_folder, camera_perspective_name, "sample_img.png")
        self.saved_keypoints_path = os.path.join(camera_calibration_folder, camera_perspective_name, "keypoints.npy")

        self.model_saves_folder = os.path.join(base_folder, "model_saves") # Contains one subfolder per model type (see ModelType in model_utils.py), then one folder per run
        self.logs_folder = os.path.join(base_folder, "logs") # Same layout as model_saves
        self.model_type_folder_names = ("full", "bounce", "original") # Must match the ModelType values; not imported to avoid a circular import (model_utils -> projector -> paths)

        self.inference_trajectory_path = os.path.join(base_folder, "inference.npz")

        # TODO: Move the sample_img.png into the keypoints folder; each img/keypoint set should be its own subfolder within keypoints folder


        if not os.path.exists(base_raw_data_folder):
            os.mkdir(base_raw_data_folder)

        if not os.path.exists(self.raw_data_folder):
            os.mkdir(self.raw_data_folder)

        if not os.path.exists(self.processed_data_folder):
            os.mkdir(self.processed_data_folder)

        if not os.path.exists(self.model_saves_folder):
            os.mkdir(self.model_saves_folder)

        if not os.path.exists(self.logs_folder):
            os.mkdir(self.logs_folder)

        for model_type_folder_name in self.model_type_folder_names:
            for parent_folder in (self.model_saves_folder, self.logs_folder):

                if not os.path.exists(os.path.join(parent_folder, model_type_folder_name)):
                    os.mkdir(os.path.join(parent_folder, model_type_folder_name))
        
        if not os.path.exists(intrinsics_folder):
            os.mkdir(intrinsics_folder)
        
        if not os.path.exists(extrinsics_folder):
            os.mkdir(extrinsics_folder)

        if not os.path.exists(camera_calibration_folder):
            os.mkdir(camera_calibration_folder)

        if not os.path.exists(os.path.join(camera_calibration_folder, camera_perspective_name)):
            os.mkdir(os.path.join(camera_calibration_folder, camera_perspective_name))
        

    def model_folder(self, model_type: str, name: str):
        """
        name doesn't have extensions
        """
        return os.path.join(self.model_saves_folder, model_type, name)


    def model_path(self, model_type: str, name: str):
        """
        name doesn't have extensions
        """
        return os.path.join(self.model_folder(model_type, name), f"{name}.pt")


    def log_folder(self, model_type: str, name: str):
        """
        name doesn't have extensions
        """
        return os.path.join(self.logs_folder, model_type, name)


if __name__ == "__main__":
    paths = Paths()