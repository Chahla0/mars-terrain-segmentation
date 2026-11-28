import glob
import os

import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

HF_REPO = 'chahla0/mars-terrain-unet'   # <-- change this
WEIGHTS = 'best_unet.pt'
SIZE = 256
CLASSES = ['Soil', 'Bedrock', 'Sand', 'Big rock']
COLORS = np.array([[181, 126, 80], [120, 120, 130],
                   [240, 210, 90], [220, 40, 40]], dtype=np.uint8)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@st.cache_resource
def load_model():
    path = hf_hub_download(HF_REPO, WEIGHTS)
    model = smp.Unet('resnet34', encoder_weights=None, in_channels=3, classes=4)
    model.load_state_dict(torch.load(path, map_location='cpu'))
    model.eval()
    return model


def predict(model, img):
    small = img.resize((SIZE, SIZE), Image.BILINEAR)
    x = ((np.array(small, dtype=np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
    with torch.no_grad():
        return model(torch.from_numpy(x)[None]).argmax(1)[0].numpy()


st.set_page_config(page_title='Mars Terrain Segmentation', layout='wide')
st.title('Mars Terrain Segmentation')
st.write('A U-Net (ResNet34) trained on the Curiosity images of NASA JPL\'s AI4Mars dataset. '
         'It labels every pixel as soil, bedrock, sand or big rock.')

model = load_model()

examples = sorted(glob.glob('examples/*.jpg'))
source = st.sidebar.radio('Image source', ['Example image', 'Upload my own'])
img = None
if source == 'Example image' and examples:
    name = st.sidebar.selectbox('Example', examples, format_func=os.path.basename)
    img = Image.open(name).convert('RGB')
elif source == 'Upload my own':
    up = st.sidebar.file_uploader('Upload a Mars rover photo', type=['jpg', 'jpeg', 'png'])
    if up:
        img = Image.open(up).convert('RGB')
alpha = st.sidebar.slider('Overlay strength', 0.0, 1.0, 0.5)

if img is None:
    st.info('Choose an example image or upload a photo in the sidebar.')
else:
    pred = predict(model, img)
    mask = Image.fromarray(COLORS[pred]).resize(img.size, Image.NEAREST)
    overlay = Image.blend(img, mask, alpha)

    left, right = st.columns(2)
    left.subheader('Original')
    left.image(img)
    right.subheader('Predicted terrain')
    right.image(overlay)

    st.subheader('Terrain share')
    for i, (c, color) in enumerate(zip(CLASSES, COLORS)):
        rgb = tuple(int(v) for v in color)
        pct = (pred == i).mean() * 100
        st.markdown(f'<span style="background:rgb{rgb};padding:2px 14px;'
                    f'border-radius:3px">&nbsp;</span> {c}: **{pct:.1f}%**',
                    unsafe_allow_html=True)

st.caption('Trained on Curiosity images only, at 256x256 resolution, so photos from other '
           'rovers or other cameras may give poor results. Big rocks are the hardest class '
           '(validation IoU about 0.46).')
