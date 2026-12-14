"""U-Net++ inference. Training geometry is preserved and reversed for display."""
import json
import threading
from pathlib import Path
import cv2
import numpy as np


def letterbox(rgb, size=256):
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    y, x = (size - nh) // 2, (size - nw) // 2
    canvas = np.empty((size, size, 3), np.uint8)
    canvas[:] = np.median(rgb.reshape(-1, 3), axis=0).astype(np.uint8)
    canvas[y:y+nh, x:x+nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return canvas, (x, y, nw, nh)


def restore_mask(probabilities, geometry, shape, threshold):
    x, y, nw, nh = geometry
    h, w = shape[:2]
    binary = np.uint8(probabilities[y:y+nh, x:x+nw] >= threshold) * 255
    return cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)


def crop_roi(rgb, bbox, margin):
    h, w = rgb.shape[:2]
    pad = round(margin * max(bbox['w'], bbox['h']))
    x0, y0 = max(0, bbox['x']-pad), max(0, bbox['y']-pad)
    x1, y1 = min(w, bbox['x']+bbox['w']+pad), min(h, bbox['y']+bbox['h']+pad)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Zone de fruit vide')
    return rgb[y0:y1, x0:x1], (x0, y0, x1, y1)


class DefectSegmentation:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.model = None
        self.config = None
        self.error = None
        self.lock = threading.Lock()

    @property
    def model_path(self):
        return self.folder / 'fruitvision_unetplusplus.keras'

    @property
    def config_path(self):
        return self.folder / 'segmentation_config.json'

    def status(self):
        return {'ready': self.model is not None, 'model_file_present': self.model_path.is_file(),
                'config_file_present': self.config_path.is_file(), 'error': self.error,
                'threshold': self.config['threshold'] if self.config else None}

    def load(self):
        with self.lock:
            if self.model is not None:
                return
            try:
                import tensorflow as tf
                conf = json.loads(self.config_path.read_text(encoding='utf-8'))
                if (conf['input_size'] != [256, 256] or conf['input_channels'] != 'RGB'
                    or conf['input_range'] != '0..255' or not 0 < float(conf['threshold']) < 1
                    or not 0 <= float(conf['fruit_crop_margin']) <= 0.5):
                    raise ValueError('Configuration U-Net++ incompatible')
                model = tf.keras.models.load_model(str(self.model_path), compile=False)
                if tuple(model.input_shape[1:]) != (256,256,3) or tuple(model.output_shape[1:]) != (256,256,1):
                    raise ValueError('Dimensions U-Net++ incompatibles')
                self.model, self.config, self.error = model, conf, None
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'
                raise

    def predict(self, rgb, fruit_mask=None, bbox=None):
        self.load()
        # Bound runtime memory; preserve aspect ratio and all image coordinates.
        h, w = rgb.shape[:2]
        scale = min(1., 900 / max(h,w))
        if scale < 1:
            rgb = cv2.resize(rgb, (max(1,round(w*scale)),max(1,round(h*scale))), interpolation=cv2.INTER_AREA)
            if bbox is not None:
                bbox = {k: max(1 if k in ('w','h') else 0, round(v*scale)) for k,v in bbox.items()}
        h, w = rgb.shape[:2]
        if fruit_mask is not None:
            fruit_mask = cv2.resize(fruit_mask, (w,h), interpolation=cv2.INTER_NEAREST) > 0
        # For single images without a detector bbox use the approximate OpenCV silhouette.
        if bbox is None and fruit_mask is not None and fruit_mask.any():
            x,y,bw,bh = cv2.boundingRect(fruit_mask.astype(np.uint8))
            bbox = dict(x=x,y=y,w=bw,h=bh)
        roi, (x0,y0,x1,y1) = crop_roi(rgb,bbox,float(self.config['fruit_crop_margin'])) if bbox else (rgb,(0,0,w,h))
        image, geometry = letterbox(roi)
        with self.lock:
            p = np.asarray(self.model.predict(image[None].astype(np.float32), verbose=0))[0,:,:,0]
        if p.shape != (256,256) or not np.isfinite(p).all():
            raise ValueError('Sortie U-Net++ invalide')
        threshold = float(self.config['threshold'])
        mask = np.zeros((h,w), np.uint8)
        mask[y0:y1,x0:x1] = restore_mask(p,geometry,roi.shape,threshold)
        selected = mask > 0
        crop_pct = 100 * np.count_nonzero(selected) / ((x1-x0)*(y1-y0))
        fruit_pct = None
        if fruit_mask is not None and fruit_mask.any():
            fruit_pct = 100 * np.count_nonzero(selected & fruit_mask) / np.count_nonzero(fruit_mask)
        overlay = rgb.copy()
        overlay[selected] = np.round(rgb[selected]*0.55 + np.array([240,35,80])*0.45).astype(np.uint8)
        contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,contours,-1,(240,35,80),max(1,round(max(h,w)/450)))
        n,_,_,_ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        return {'mask':mask,'overlay':overlay,'rgb':rgb, 'summary': {
            'ready':True, 'method':'U-Net++', 'threshold':threshold, 'regions':int(n-1),
            'crop_percent':round(float(crop_pct),3), 'fruit_percent':None if fruit_pct is None else round(float(fruit_pct),3),
            'roi':dict(x=x0,y=y0,w=x1-x0,h=y1-y0), 'roi_source':'estimated_fruit' if bbox else 'full_image',
            'note':'Masque binaire de défauts visuels, sans typologie. Surface du fruit estimée par OpenCV.'}}
