import base64
import os
import string
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from flask import Flask, request, render_template, jsonify
from matplotlib.figure import Figure

import config
from model import MnistModel, BetterModel
from preprocess import split_characters, prepare

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
LABELS = {'digits': string.digits, 'letters': string.ascii_uppercase}
# first file found wins: the improved model, otherwise your old one
CANDIDATES = {
    'digits': [('digits_v2.pt', BetterModel), ('mnist.pt', MnistModel)],
    'letters': [('letters_v2.pt', BetterModel), ('emnist_letters.pt', MnistModel)],
}
MAX_CHARS = 20

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 4 * 1024 * 1024


def load_models():
    models = {}
    for mode, options in CANDIDATES.items():
        for name, cls in options:
            path = os.path.join(BASE_DIR, 'checkpoint', name)
            if os.path.exists(path):
                model = cls(len(LABELS[mode]))
                model.load_state_dict(torch.load(path, map_location=DEVICE))
                models[mode] = model.to(DEVICE).eval()
                print(f'{mode}: using checkpoint/{name}')
                break
    return models


MODELS = load_models()


def decode_image(data_url):
    """'data:image/png;base64,...' -> array with white ink on black."""
    img = Image.open(BytesIO(base64.b64decode(data_url.split(',', 1)[-1])))
    img = img.getchannel('A') if img.mode == 'RGBA' else img.convert('L')
    return np.array(img)


def png_base64(img):
    buf = BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def feature_maps_png(maps):
    """The first 16 feature maps of the first conv layer."""
    fig = Figure(figsize=(6, 6), facecolor='white')
    for ax, m in zip(fig.subplots(4, 4).flat, maps[:16]):
        ax.imshow(m, cmap='Purples')
        ax.set_xticks([])
        ax.set_yticks([])
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def predict(arr, mode):
    if mode not in LABELS:
        raise ValueError('Mode must be digits or letters.')
    if mode not in MODELS:
        raise ValueError(f'No {mode} model found. Run "python train_all.py" first.')
    parts = split_characters(arr)
    if not parts:
        raise ValueError('Nothing to read. Please draw a bit bigger.')
    if len(parts) > MAX_CHARS:
        raise ValueError(f'Please write at most {MAX_CHARS} characters.')

    inputs = [prepare(piece) for piece, _ in parts]
    x = torch.from_numpy(np.stack(inputs)).unsqueeze(1).to(DEVICE)
    model = MODELS[mode]
    with torch.no_grad():
        probs = torch.exp(model(x)).cpu()
        maps = model.conv1A(x[:1])[0].cpu().numpy()

    chars = []
    for (_, space), seen, p in zip(parts, inputs, probs):
        values, index = p.topk(3)
        chars.append({
            'space': bool(space),
            'image': png_base64(Image.fromarray((seen * 255).astype(np.uint8))),
            'top': [{'char': LABELS[mode][i], 'p': round(v * 100, 1)}
                    for v, i in zip(values.tolist(), index.tolist())],
        })
    return chars, feature_maps_png(maps)


@app.route('/process', methods=['POST'])
def process():
    try:
        arr = decode_image(request.get_data(as_text=True))
        chars, maps = predict(arr, request.args.get('mode', 'digits'))
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception:
        app.logger.exception('prediction failed')
        return jsonify({'error': 'Prediction failed. Check the terminal for details.'}), 500
    return jsonify({'chars': chars, 'maps': maps})


@app.route('/', methods=['GET'])
def start():
    return render_template('default.html')


if __name__ == '__main__':
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG_MODE)
