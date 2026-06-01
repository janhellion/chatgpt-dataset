import os
import json
import re
from collections import defaultdict, Counter
from pathlib import Path
import pandas as pd
from datetime import datetime
import hashlib

class ChatGPTDatasetProcessor:
    def __init__(self, input_folder, output_folder):
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(exist_ok=True)
        
        # Create organized subfolders
        (self.output_folder / "by_topic").mkdir(exist_ok=True)
        (self.output_folder / "summaries").mkdir(exist_ok=True)
        (self.output_folder / "knowledge_base").mkdir(exist_ok=True)
        (self.output_folder / "metadata").mkdir(exist_ok=True)
        
        self.conversations = []
        self.topics = defaultdict(list)
        self.keywords = Counter()
        
    def extract_conversation_metadata(self, file_path):
        """Extract metadata from a single conversation file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Try to parse as JSON first (ChatGPT export format)
            if file_path.suffix.lower() == '.json':
                data = json.loads(content)
                return self.parse_json_conversation(data, file_path)
            else:
                return self.parse_text_conversation(content, file_path)
                
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None
    
    def parse_json_conversation(self, data, file_path):
        """Parse ChatGPT JSON export format"""
        conversation_data = {
            'file_path': str(file_path),
            'title': data.get('title', 'Untitled'),
            'create_time': data.get('create_time', ''),
            'messages': [],
            'topics': [],
            'key_points': [],
            'code_blocks': [],
            'questions_asked': [],
            'solutions_provided': []
        }
        
        current_thread = []
        
        # Process messages
        if 'mapping' in data:
            for msg_id, msg_data in data['mapping'].items():
                if msg_data.get('message'):
                    message = msg_data['message']
                    if message.get('content') and message['content'].get('parts'):
                        role = message.get('author', {}).get('role', 'unknown')
                        content = ' '.join(message['content']['parts'])
                        
                        current_thread.append({
                            'role': role,
                            'content': content
                        })
        
        conversation_data['messages'] = current_thread
        
        # Extract key information
        full_text = ' '.join([msg['content'] for msg in current_thread])
        conversation_data.update(self.extract_insights(full_text))
        
        return conversation_data
    
    def parse_text_conversation(self, content, file_path):
        """Parse plain text conversation"""
        conversation_data = {
            'file_path': str(file_path),
            'title': file_path.stem,
            'create_time': '',
            'messages': [],
            'topics': [],
            'key_points': [],
            'code_blocks': [],
            'questions_asked': [],
            'solutions_provided': []
        }
        
        # Simple parsing for text format
        lines = content.split('\n')
        current_role = None
        current_content = []
        
        for line in lines:
            line = line.strip()
            if line.startswith(('Human:', 'User:', 'You:')):
                if current_role and current_content:
                    conversation_data['messages'].append({
                        'role': current_role,
                        'content': ' '.join(current_content)
                    })
                current_role = 'user'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else line]
            elif line.startswith(('Assistant:', 'ChatGPT:', 'AI:')):
                if current_role and current_content:
                    conversation_data['messages'].append({
                        'role': current_role,
                        'content': ' '.join(current_content)
                    })
                current_role = 'assistant'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else line]
            elif line:
                current_content.append(line)
        
        # Add final message
        if current_role and current_content:
            conversation_data['messages'].append({
                'role': current_role,
                'content': ' '.join(current_content)
            })
        
        # Extract insights
        conversation_data.update(self.extract_insights(content))
        
        return conversation_data
    
    def extract_insights(self, text):
        """Extract key insights from conversation text"""
        insights = {
            'topics': [],
            'key_points': [],
            'code_blocks': [],
            'questions_asked': [],
            'solutions_provided': []
        }
        
        # Extract code blocks
        code_pattern = r'```(\w+)?\n(.*?)```'
        code_matches = re.findall(code_pattern, text, re.DOTALL)
        insights['code_blocks'] = [{'language': lang or 'unknown', 'code': code.strip()} 
                                 for lang, code in code_matches]
        
        # Extract questions (simple heuristic)
        question_pattern = r'[.!?]\s*([^.!?]*\?[^.!?]*)'
        questions = re.findall(question_pattern, text)
        insights['questions_asked'] = [q.strip() for q in questions if len(q.strip()) > 10]
        
        # Extract potential topics (words that appear frequently and are likely topics)
        # Remove common words and extract meaningful terms
        words = re.findall(r'\b[A-Za-z]{3,}\b', text.lower())
        common_words = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 
                       'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 
                       'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'who', 'boy',
                       'did', 'she', 'use', 'her', 'way', 'many', 'than', 'them', 'well',
                       'were', 'will', 'with', 'have', 'this', 'that', 'they', 'there',
                       'what', 'your', 'when', 'make', 'time', 'very', 'just', 'know',
                       'take', 'into', 'year', 'good', 'some', 'could', 'would', 'like'}
        
        filtered_words = [w for w in words if w not in common_words and len(w) > 3]
        word_freq = Counter(filtered_words)
        insights['topics'] = [word for word, freq in word_freq.most_common(10) if freq > 2]
        
        return insights
    
    def process_all_conversations(self):
        """Process all conversation files"""
        print(f"Processing conversations from {self.input_folder}...")
        
        file_count = 0
        processed_count = 0
        
        for file_path in self.input_folder.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in ['.json', '.txt', '.md']:
                file_count += 1
                conv_data = self.extract_conversation_metadata(file_path)
                if conv_data:
                    self.conversations.append(conv_data)
                    processed_count += 1
                    
                    # Update global counters
                    for topic in conv_data['topics']:
                        self.topics[topic].append(conv_data)
                    
                    print(f"Processed {processed_count}/{file_count}: {file_path.name}")
        
        print(f"Successfully processed {processed_count} out of {file_count} files")
        return processed_count
    
    def generate_topic_summaries(self):
        """Generate summary documents for each major topic"""
        print("Generating topic summaries...")
        
        topic_stats = {}
        for topic, conversations in self.topics.items():
            if len(conversations) >= 3:  # Only topics with multiple conversations
                topic_stats[topic] = {
                    'count': len(conversations),
                    'conversations': conversations
                }
        
        # Create topic-based files for ChatRTX
        for topic, stats in sorted(topic_stats.items(), key=lambda x: x[1]['count'], reverse=True):
            topic_file = self.output_folder / "by_topic" / f"{topic}.txt"
            
            with open(topic_file, 'w', encoding='utf-8') as f:
                f.write(f"# Topic: {topic.title()}\n\n")
                f.write(f"This document contains {stats['count']} conversations about {topic}\n\n")
                
                for i, conv in enumerate(stats['conversations'][:10], 1):  # Limit to top 10
                    f.write(f"## Conversation {i}: {conv['title']}\n\n")
                    
                    # Include key messages
                    for msg in conv['messages'][:6]:  # First few messages
                        if len(msg['content']) > 50:  # Skip very short messages
                            f.write(f"**{msg['role'].title()}:** {msg['content'][:500]}...\n\n")
                    
                    # Include code blocks if any
                    if conv['code_blocks']:
                        f.write("### Code Examples:\n")
                        for code in conv['code_blocks'][:2]:  # First 2 code blocks
                            f.write(f"```{code['language']}\n{code['code'][:300]}...\n```\n\n")
                    
                    f.write("---\n\n")
        
        print(f"Generated {len(topic_stats)} topic summary files")
        return topic_stats
    
    def create_master_knowledge_base(self):
        """Create consolidated knowledge base files"""
        print("Creating master knowledge base...")
        
        # Create summary of all conversations
        summary_file = self.output_folder / "knowledge_base" / "conversation_summary.txt"
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("# ChatGPT Conversations Knowledge Base\n\n")
            f.write(f"Total conversations processed: {len(self.conversations)}\n")
            f.write(f"Processing date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Top topics
            topic_counts = Counter()
            for conv in self.conversations:
                for topic in conv['topics']:
                    topic_counts[topic] += 1
            
            f.write("## Most Discussed Topics:\n")
            for topic, count in topic_counts.most_common(20):
                f.write(f"- {topic.title()}: {count} conversations\n")
            
            f.write("\n## Key Insights and Patterns:\n")
            
            # Collect all code languages used
            all_languages = Counter()
            all_questions = []
            
            for conv in self.conversations:
                for code_block in conv['code_blocks']:
                    all_languages[code_block['language']] += 1
                all_questions.extend(conv['questions_asked'][:2])  # Top 2 questions per conv
            
            if all_languages:
                f.write("\n### Programming Languages Discussed:\n")
                for lang, count in all_languages.most_common(10):
                    f.write(f"- {lang}: {count} code examples\n")
            
            if all_questions:
                f.write("\n### Sample Questions Asked:\n")
                for i, question in enumerate(all_questions[:20], 1):
                    f.write(f"{i}. {question}\n")
        
        # Create metadata file
        metadata_file = self.output_folder / "metadata" / "processing_report.json"
        
        metadata = {
            'processing_date': datetime.now().isoformat(),
            'total_files_processed': len(self.conversations),
            'top_topics': dict(Counter([topic for conv in self.conversations 
                                      for topic in conv['topics']]).most_common(20)),
            'programming_languages': dict(Counter([code['language'] 
                                                 for conv in self.conversations 
                                                 for code in conv['code_blocks']]).most_common()),
            'files_by_topic_count': len(self.topics),
            'output_structure': {
                'by_topic': f"{len(self.topics)} topic files",
                'summaries': "1 master summary",
                'knowledge_base': "1 consolidated knowledge base",
                'metadata': "1 processing report"
            }
        }
        
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Created master knowledge base and metadata files")
        
    def generate_chatrtx_ready_dataset(self):
        """Create the final organized dataset ready for ChatRTX"""
        print("Generating ChatRTX-ready dataset...")
        
        # Process all conversations
        processed_count = self.process_all_conversations()
        
        if processed_count == 0:
            print("No conversations were processed. Check your input folder and file formats.")
            return
        
        # Generate organized content
        topic_stats = self.generate_topic_summaries()
        self.create_master_knowledge_base()
        
        # Create instruction file for ChatRTX usage
        instructions_file = self.output_folder / "README_ChatRTX_Setup.txt"
        
        with open(instructions_file, 'w', encoding='utf-8') as f:
            f.write("# ChatRTX Dataset Setup Instructions\n\n")
            f.write("This dataset has been automatically processed from your ChatGPT conversations.\n\n")
            f.write("## Dataset Structure:\n")
            f.write("- `by_topic/`: Files organized by discussion topics\n")
            f.write("- `knowledge_base/`: Consolidated summaries and insights\n")
            f.write("- `summaries/`: Quick reference files\n")
            f.write("- `metadata/`: Processing information and statistics\n\n")
            f.write("## ChatRTX Setup:\n")
            f.write("1. Point ChatRTX to this entire folder as your dataset\n")
            f.write("2. Wait for vector embedding generation to complete\n")
            f.write("3. Test with queries like:\n")
            f.write("   - 'What programming languages were discussed?'\n")
            f.write("   - 'Show me examples about [specific topic]'\n")
            f.write("   - 'What questions were asked about [topic]?'\n")
            f.write("   - 'Find code examples for [language/framework]'\n\n")
            f.write(f"## Processing Results:\n")
            f.write(f"- Total conversations processed: {processed_count}\n")
            f.write(f"- Major topics identified: {len(topic_stats)}\n")
            f.write(f"- Files created for ChatRTX: {len(list(self.output_folder.rglob('*.txt')))}\n")
        
        print(f"\n✅ Dataset processing complete!")
        print(f"📁 Output folder: {self.output_folder}")
        print(f"📊 Processed {processed_count} conversations")
        print(f"🏷️  Identified {len(topic_stats)} major topics")
        print(f"📄 Created {len(list(self.output_folder.rglob('*.txt')))} organized files")
        print(f"\nNext step: Point ChatRTX to the '{self.output_folder}' folder as your dataset.")


# Usage example
if __name__ == "__main__":
    # Set your paths here - UPDATE THESE TO YOUR ACTUAL FOLDERS
    input_folder = r"D:\Vault\Programs\Scripts\ChatGPTDataset\input"    # Folder with your 383 files
    output_folder = r"D:\Vault\Programs\Scripts\ChatGPTDataset\output"  # Where to create organized dataset
    
    processor = ChatGPTDatasetProcessor(input_folder, output_folder)
    processor.generate_chatrtx_ready_dataset()