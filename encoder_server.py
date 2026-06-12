from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
model = SentenceTransformer('all-MiniLM-L6-v2')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    inputs = data.get('inputs', [])
    normalize = data.get('normalize', False)
    embeddings = model.encode(inputs, normalize_embeddings=normalize).tolist()
    return jsonify({'results': embeddings})

if __name__ == '__main__':
    print('Encoder server running on port 8085...')
    app.run(host='0.0.0.0', port=8085)