import json
import os

def convert_chatgpt_json_to_txt(input_file, output_file, format_style="conversation"):
    """
    Convert ChatGPT JSON/JSONL dataset to TXT format for Nvidia ChatRTX
    
    Args:
        input_file: Path to input JSON or JSONL file
        output_file: Path to output TXT file
        format_style: 'conversation', 'qa_pairs', or 'sequential'
    """
    
    # Check if file is JSONL format
    if input_file.endswith('.jsonl'):
        # Read JSONL file (one JSON object per line)
        data = []
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"Skipping invalid JSON line: {line[:50]}...")
                        continue
    else:
        # Read regular JSON file
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        
        # Handle different JSON structures
        conversations = []
        
        if input_file.endswith('.jsonl'):
            # For JSONL files, each line might be a message or a conversation
            if all(isinstance(item, dict) and 'role' in item for item in data[:5]):
                # Each line is a message - group them as one conversation
                conversations = [{'messages': data}]
            elif all(isinstance(item, dict) and 'messages' in item for item in data[:5]):
                # Each line is a conversation
                conversations = data
            else:
                # Try to process as individual items
                conversations = data
        else:
            # Handle regular JSON files
            if isinstance(data, list):
                conversations = data
            elif isinstance(data, dict) and 'conversations' in data:
                conversations = data['conversations']
            elif isinstance(data, dict) and 'messages' in data:
                conversations = [data]
            else:
                print("Unknown JSON structure. Trying to process as single conversation...")
                conversations = [data]
        
        for i, conv in enumerate(conversations):
            # Extract messages from conversation
            messages = []
            
            if 'messages' in conv:
                messages = conv['messages']
            elif 'mapping' in conv:  # OpenAI export format
                messages = extract_from_mapping(conv['mapping'])
            else:
                continue
            
            # Write conversation based on format style
            if format_style == "conversation":
                f.write(f"=== Conversation {i+1} ===\n\n")
                
                for msg in messages:
                    role = msg.get('role', 'unknown')
                    content = msg.get('content', '')
                    
                    if isinstance(content, list):
                        # Handle content that might be a list of parts
                        content = ' '.join([part.get('text', str(part)) if isinstance(part, dict) else str(part) for part in content])
                    
                    if content.strip():
                        f.write(f"{role.upper()}: {content.strip()}\n\n")
                
                f.write("\n" + "="*50 + "\n\n")
            
            elif format_style == "qa_pairs":
                # Extract Q&A pairs
                for j in range(0, len(messages)-1, 2):
                    if j+1 < len(messages):
                        question = messages[j].get('content', '').strip()
                        answer = messages[j+1].get('content', '').strip()
                        
                        if question and answer:
                            f.write(f"Q: {question}\n")
                            f.write(f"A: {answer}\n\n")
            
            elif format_style == "sequential":
                # Simple sequential text
                for msg in messages:
                    content = msg.get('content', '')
                    if isinstance(content, list):
                        content = ' '.join([part.get('text', str(part)) if isinstance(part, dict) else str(part) for part in content])
                    
                    if content.strip():
                        f.write(f"{content.strip()}\n\n")

def extract_from_mapping(mapping):
    """Extract messages from OpenAI's mapping format"""
    messages = []
    
    # Find root message and traverse the conversation tree
    for node_id, node in mapping.items():
        if node.get('message') and node['message'].get('content'):
            message = node['message']
            if message['content']['content_type'] == 'text':
                messages.append({
                    'role': message['author']['role'],
                    'content': ''.join(message['content']['parts'])
                })
    
    return messages

def batch_convert_directory(input_dir, output_dir, format_style="conversation"):
    """Convert all JSON and JSONL files in a directory"""
    
    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist!")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Look for both .json and .jsonl files
    json_files = [f for f in os.listdir(input_dir) if f.endswith(('.json', '.jsonl'))]
    
    if not json_files:
        print(f"No JSON or JSONL files found in '{input_dir}'")
        print(f"Files in directory: {os.listdir(input_dir)}")
        return
    
    print(f"Found {len(json_files)} files to convert:")
    for f in json_files:
        print(f"  - {f}")
    print()
    
    for filename in json_files:
        input_path = os.path.join(input_dir, filename)
        # Handle both .json and .jsonl extensions
        if filename.endswith('.jsonl'):
            output_filename = filename.replace('.jsonl', '.txt')
        else:
            output_filename = filename.replace('.json', '.txt')
        output_path = os.path.join(output_dir, output_filename)
        
        try:
            convert_chatgpt_json_to_txt(input_path, output_path, format_style)
            print(f"✓ Converted: {filename} -> {output_filename}")
        except Exception as e:
            print(f"✗ Error converting {filename}: {str(e)}")

# Example usage
if __name__ == "__main__":
    
    # OPTION 1: Single file conversion (JSON or JSONL)
    # convert_chatgpt_json_to_txt(
    #     input_file="conversations.jsonl",  # or .json
    #     output_file="chatrtx_data.txt",
    #     format_style="conversation"
    # )
    
    # OPTION 2: Batch convert entire directory (RECOMMENDED FOR DATASETS)
    # This now handles both .json and .jsonl files!
    batch_convert_directory(
        input_dir="input_json/",      # Put all your JSON/JSONL files here
        output_dir="output_txt/",     # Converted TXT files go here
        format_style="conversation"   # or "qa_pairs" or "sequential"
    )
    
    print("Batch conversion complete!")