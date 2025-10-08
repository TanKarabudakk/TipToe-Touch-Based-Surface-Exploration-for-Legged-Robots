import mujoco
import numpy as np
import cv2

class CameraDataCollector:
    def __init__(self, model, camera_name: str, image_size: tuple[int, int] | None = None):
        self.model = model
        self.camera_name = camera_name
        if image_size is None:
            self.image_width, self.image_height = 160, 120
        else:
            w, h = image_size
            self.image_width = max(int(w), 32)
            self.image_height = max(int(h), 32)
        try:
            self.renderer = mujoco.Renderer(model, self.image_width, self.image_height)
        except TypeError:
            # Older mujoco backends ignore width/height in ctor; fall back to default renderer size.
            self.renderer = mujoco.Renderer(model)
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.cam_id == -1:
            raise ValueError(f"Camera '{camera_name}' not found in the model XML.")

    def get_rgb(self, data):
        self.renderer.update_scene(data, camera=self.cam_id)
        rgb = self.renderer.render()
        if rgb.shape[1] != self.image_width or rgb.shape[0] != self.image_height:
            rgb = cv2.resize(rgb, (self.image_width, self.image_height), interpolation=cv2.INTER_AREA)
        return rgb

    def get_depth(self, data):
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.cam_id)
        depth = self.renderer.render()
        self.renderer.disable_depth_rendering()
        depth -= depth.min()
        depth /= 2 * depth[depth <= 1].mean()
        return (255 * np.clip(depth, 0, 1)).astype(np.uint8)

    def get_segmentation(self, data):
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(data, camera=self.cam_id)
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        geom_ids = seg[:, :, 0].astype(np.float64) + 1
        geom_ids /= geom_ids.max()
        return (255 * geom_ids).astype(np.uint8)

    def get_surface_features(self, data):
        rgb = self.get_rgb(data)

        # Use only bottom half (closer to the contact region) and downsample again for speed
        h = rgb.shape[0]
        rgb = rgb[h // 2 :, :, :]
        if rgb.shape[0] > 64 or rgb.shape[1] > 64:
            rgb = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)

        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        features = []

        # Color features (HSV channels)
        for i in range(3):
            features.append(np.mean(hsv[:, :, i]))
            features.append(np.std(hsv[:, :, i]))

        # Texture features (grayscale)
        features.append(np.mean(gray))
        features.append(np.std(gray))
        features.append(np.var(gray))

        # Edge density (simple texture measure)
        edges = cv2.Canny(gray, 100, 200)
        features.append(np.mean(edges) / 255.0)

        feat = np.asarray(features, dtype=np.float32)
        # Normalize statistics that stem from 0-255 image ranges so distance checks remain meaningful.
        # HSV/grayscale means and standard deviations live in [0, 255]; variance in [0, 255**2].
        # Edge density is already normalized by 255 above.
        feat[:6] /= 255.0  # HSV mean/std for H, S, V
        feat[6] /= 255.0   # grayscale mean
        feat[7] /= 255.0   # grayscale std
        feat[8] /= 255.0 ** 2  # grayscale variance
        return feat
