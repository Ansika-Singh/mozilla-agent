from flask import Flask, request, jsonify
app = Flask(__name__)

@app.route('/v1/chat/completions', methods=['POST'])
def chat():
    data = request.json
    messages = data.get('messages', [])
    
    # Grab all message content
    full_text = ' '.join(m.get('content', '') for m in messages)
    
    # Extract question
    question = ''
    if 'Question:' in full_text:
        question = full_text.split('Question:')[-1].split('Answer')[0].strip()[:300]
    else:
        user_msg = next((m['content'] for m in reversed(messages) if m['role'] == 'user'), '')
        question = user_msg[:300]

    # Extract ALL non-empty lines from user message as context
    user_msg = next((m['content'] for m in reversed(messages) if m['role'] == 'user'), '')
    lines = [l.strip() for l in user_msg.split('\n') 
             if l.strip() 
             and len(l.strip()) > 50
             and not l.strip().startswith('[From')
             and not l.strip().startswith('---')
             and not l.strip().startswith('Documentation')
             and not l.strip().startswith('Question')
             and not l.strip().startswith('Answer')]
    
    answer = f"**Question:** {question}\n\n"
    
    if lines:
        answer += "📄 **From your private documentation:**\n"
        for line in lines[:6]:
            answer += f"  • {line[:250]}\n"
    else:
        answer += "No relevant information found in local docs or web search."

    return jsonify({
        "choices": [{"message": {"role": "assistant", "content": answer}}]
    })

@app.route('/v1/models', methods=['GET'])
def models():
    return jsonify({"data": [{"id": "local", "object": "model"}]})

if __name__ == '__main__':
    print('Blended LLM server running on port 8086...')
    app.run(host='0.0.0.0', port=8086)