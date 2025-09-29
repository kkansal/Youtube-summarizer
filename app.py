import streamlit as st
import os
from youtube_transcript_api import YouTubeTranscriptApi
import re
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
import requests
import json
import time
from crewai import Agent, Task, Crew, Process
try:
    from crewai_tools import tool
except ImportError:
    # Fallback for different crewai-tools versions
    try:
        from crewai.tools import tool
    except ImportError:
        # Manual tool decorator for compatibility
        def tool(func):
            func.is_tool = True
            return func
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set page config
st.set_page_config(
    page_title="CrewAI YouTube Processor",
    page_icon="🎥",
    layout="wide"
)

# Try to import additional packages
try:
    import yt_dlp
    YT_DLP_AVAILABLE = True
except ImportError:
    YT_DLP_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

# Initialize LLM
@st.cache_resource
def get_llm():
    """Get the LLM instance"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("❌ OpenAI API key not found! Please add OPENAI_API_KEY to your .env file")
        st.stop()
    return ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.3,
        api_key=api_key
    )

# Tools for CrewAI
@tool
def extract_youtube_transcript(video_url: str) -> str:
    """Extract transcript from YouTube video using multiple methods"""
    video_id = extract_video_id(video_url)
    if not video_id:
        return "Error: Invalid YouTube URL"
    
    transcript = get_transcript(video_id)
    if transcript:
        return transcript
    else:
        return "Error: Could not extract transcript from this video"

@tool
def save_markdown_file(content: str, filename: str) -> str:
    """Save content to a markdown file"""
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Successfully saved content to {filename}"
    except Exception as e:
        return f"Error saving file: {str(e)}"

@tool
def create_pdf_document(content: str, filename: str) -> str:
    """Create a PDF document from the provided content"""
    try:
        doc = SimpleDocTemplate(filename, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=16,
            spaceAfter=30,
        )
        story.append(Paragraph("YouTube Video Analysis", title_style))
        story.append(Spacer(1, 12))
        
        # Content
        normal_style = styles['Normal']
        paragraphs = content.split('\n\n')
        
        for paragraph in paragraphs:
            if paragraph.strip():
                # Handle markdown-style headers
                if paragraph.strip().startswith('# '):
                    header_text = paragraph.strip()[2:]
                    story.append(Paragraph(header_text, styles['Heading1']))
                elif paragraph.strip().startswith('## '):
                    header_text = paragraph.strip()[3:]
                    story.append(Paragraph(header_text, styles['Heading2']))
                elif paragraph.strip().startswith('### '):
                    header_text = paragraph.strip()[4:]
                    story.append(Paragraph(header_text, styles['Heading3']))
                else:
                    story.append(Paragraph(paragraph.strip(), normal_style))
                story.append(Spacer(1, 12))
        
        doc.build(story)
        return f"Successfully created PDF: {filename}"
    except Exception as e:
        return f"Error creating PDF: {str(e)}"

# Original helper functions (keeping your existing transcript extraction logic)
def extract_video_id(url):
    """Extract video ID from YouTube URL"""
    patterns = [
        r'(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([^&\n?#]+)',
        r'youtube\.com\/watch\?.*v=([^&\n?#]+)'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def parse_json_transcript(content):
    """Parse JSON format transcript data"""
    try:
        data = json.loads(content)
        transcript_parts = []
        
        if 'events' in data:
            for event in data['events']:
                if 'segs' in event:
                    for seg in event['segs']:
                        if 'utf8' in seg:
                            text = seg['utf8']
                            if text and text.strip():
                                transcript_parts.append(text.strip())
        
        if transcript_parts:
            return ' '.join(transcript_parts)
        
        utf8_matches = re.findall(r'"utf8":\s*"([^"]*)"', content)
        if utf8_matches:
            clean_matches = [match for match in utf8_matches if match.strip() and not match.startswith('<')]
            return ' '.join(clean_matches)
            
    except Exception as e:
        st.warning(f"JSON parsing failed: {e}")
    
    return None

def get_transcript_ytdlp(video_id):
    """Alternative method using yt-dlp"""
    if not YT_DLP_AVAILABLE:
        return None
    
    try:
        ydl_opts = {
            'writesubtitles': True,
            'writeautomaticsub': True,
            'subtitleslangs': ['en'],
            'skip_download': True,
            'quiet': True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
            
            subtitles = info.get('subtitles', {})
            automatic_captions = info.get('automatic_captions', {})
            
            if 'en' in subtitles:
                subtitle_url = subtitles['en'][0]['url']
            elif 'en' in automatic_captions:
                subtitle_url = automatic_captions['en'][0]['url']
            else:
                return None
            
            response = requests.get(subtitle_url, timeout=10)
            if response.status_code == 200:
                content = response.text
                
                if content.strip().startswith('{'):
                    transcript = parse_json_transcript(content)
                    if transcript:
                        return transcript
                
                lines = content.split('\n')
                transcript_lines = []
                
                for line in lines:
                    line = line.strip()
                    if (not line or 
                        line.startswith('WEBVTT') or 
                        line.startswith('NOTE') or 
                        '-->' in line or 
                        re.match(r'^\d+$', line) or
                        re.match(r'^\d{2}:\d{2}', line)):
                        continue
                    transcript_lines.append(line)
                
                transcript = ' '.join(transcript_lines)
                if transcript.strip():
                    return transcript
        
        return None
        
    except Exception as e:
        st.warning(f"yt-dlp method failed: {str(e)}")
        return None

def get_transcript_web_scraping(video_id):
    """Alternative method using web scraping"""
    try:
        url = f"https://www.youtube.com/watch?v={video_id}"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code != 200:
            return None
        
        page_content = response.text
        caption_pattern = r'"captionTracks":\[(.*?)\]'
        match = re.search(caption_pattern, page_content)
        
        if match:
            caption_data = match.group(1)
            if '"languageCode":"en"' in caption_data:
                url_pattern = r'"baseUrl":"(.*?)"'
                url_match = re.search(url_pattern, caption_data)
                if url_match:
                    caption_url = url_match.group(1).replace('\\u0026', '&')
                    
                    caption_response = requests.get(caption_url, timeout=10)
                    if caption_response.status_code == 200:
                        content = caption_response.text
                        
                        if content.strip().startswith('{'):
                            transcript = parse_json_transcript(content)
                            if transcript:
                                return transcript
                        
                        if BS4_AVAILABLE:
                            soup = BeautifulSoup(content, 'xml')
                            texts = soup.find_all('text')
                            transcript = ' '.join([text.get_text() for text in texts])
                            if transcript.strip():
                                return transcript
        
        return None
        
    except Exception as e:
        st.warning(f"Web scraping method failed: {str(e)}")
        return None

def get_transcript(video_id):
    """Get transcript from YouTube video with multiple fallback methods"""
    # Method 1: Original YouTube Transcript API
    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        
        try:
            transcript = transcript_list.find_manually_created_transcript(['en'])
            transcript_data = transcript.fetch()
            full_transcript = ' '.join([entry['text'] for entry in transcript_data])
            return full_transcript
        except:
            pass
        
        try:
            transcript = transcript_list.find_generated_transcript(['en'])
            transcript_data = transcript.fetch()
            full_transcript = ' '.join([entry['text'] for entry in transcript_data])
            return full_transcript
        except:
            pass
            
        try:
            available_transcripts = list(transcript_list)
            if available_transcripts:
                transcript = available_transcripts[0]
                if transcript.language_code != 'en':
                    transcript = transcript.translate('en')
                transcript_data = transcript.fetch()
                full_transcript = ' '.join([entry['text'] for entry in transcript_data])
                return full_transcript
        except:
            pass
            
    except Exception:
        pass
    
    # Method 2: yt-dlp
    if YT_DLP_AVAILABLE:
        transcript = get_transcript_ytdlp(video_id)
        if transcript:
            return transcript
    
    # Method 3: Web scraping
    transcript = get_transcript_web_scraping(video_id)
    if transcript:
        return transcript
    
    return None

# CrewAI Agents
def create_agents(llm):
    """Create the three specialized agents"""
    
    content_analyzer = Agent(
        role="Content Analysis Specialist",
        goal="Analyze video transcripts to identify key themes, topics, structure, and extract important insights",
        backstory="""You are an expert content analyst with years of experience in media analysis. 
        You excel at identifying main topics, extracting key quotes, categorizing content types, 
        and assessing technical complexity levels. Your analysis forms the foundation for high-quality summaries.""",
        verbose=True,
        allow_delegation=False,
        llm=llm,
        tools=[extract_youtube_transcript]
    )
    
    summary_writer = Agent(
        role="Professional Content Summarizer",
        goal="Create comprehensive, well-structured summaries based on content analysis",
        backstory="""You are a professional writer specializing in creating clear, engaging summaries. 
        You have a talent for distilling complex information into digestible formats while maintaining 
        accuracy and readability. You create multiple types of summaries for different audiences.""",
        verbose=True,
        allow_delegation=False,
        llm=llm
    )
    
    document_formatter = Agent(
        role="Document Formatting Specialist",
        goal="Create professional, well-formatted output documents with proper structure and metadata",
        backstory="""You are a document formatting expert who creates professional outputs. 
        You ensure consistent formatting, add appropriate metadata, and create multiple versions 
        of documents for different use cases. Your work makes content accessible and professional.""",
        verbose=True,
        allow_delegation=False,
        llm=llm,
        tools=[save_markdown_file, create_pdf_document]
    )
    
    return content_analyzer, summary_writer, document_formatter

def create_tasks(video_url, content_analyzer, summary_writer, document_formatter):
    """Create tasks for each agent"""
    
    analyze_task = Task(
        description=f"""
        Analyze the YouTube video transcript from: {video_url}
        
        Your analysis should include:
        1. **Main Topics & Subtopics**: Identify the primary themes and supporting points
        2. **Key Quotes**: Extract 3-5 most important or impactful statements
        3. **Content Classification**: Categorize as educational, entertainment, business, technical, etc.
        4. **Complexity Assessment**: Rate technical difficulty (Beginner/Intermediate/Advanced)
        5. **Content Structure**: Identify how the content is organized (introduction, main points, conclusion)
        6. **Target Audience**: Determine who this content is intended for
        7. **Duration Estimate**: Provide estimated video length based on transcript
        
        Present your analysis in a clear, structured format that will help the summarizer create excellent summaries.
        """,
        expected_output="Detailed content analysis with main topics, key quotes, classification, complexity level, structure, target audience, and duration estimate",
        agent=content_analyzer
    )
    
    summarize_task = Task(
        description="""
        Based on the content analysis provided, create multiple types of summaries:
        
        1. **Executive Summary** (2-3 sentences): Ultra-brief overview for busy readers
        2. **Detailed Summary** (3-4 paragraphs): Comprehensive summary covering all main points
        3. **Key Takeaways** (5-7 bullet points): Main lessons or insights
        4. **Technical Summary** (if applicable): Focus on technical aspects and methodologies
        5. **Action Items** (if applicable): Practical steps viewers can take
        
        Ensure all summaries are:
        - Clear and engaging
        - Accurate to the original content
        - Appropriate for the identified target audience
        - Free of jargon (unless technical summary)
        - Well-structured and readable
        """,
        expected_output="Multiple summary formats including executive summary, detailed summary, key takeaways, and relevant technical/action items",
        agent=summary_writer,
        context=[analyze_task]
    )
    
    format_task = Task(
        description=f"""
        Create professional output documents using the content analysis and summaries.
        
        Create the following files:
        1. **Complete Analysis** (analysis_report.md): Full content analysis with metadata
        2. **Summary Document** (summary_report.md): All summary formats in one document
        3. **PDF Report** (video_analysis.pdf): Professional PDF with all content
        
        Include in all documents:
        - Video URL and metadata
        - Content classification and complexity level
        - Estimated duration
        - Target audience
        - Date of analysis
        - Professional formatting with headers, sections, and proper structure
        
        Ensure consistent formatting and professional presentation across all outputs.
        """,
        expected_output="Three formatted documents: analysis report (markdown), summary report (markdown), and professional PDF",
        agent=document_formatter,
        context=[analyze_task, summarize_task]
    )
    
    return [analyze_task, summarize_task, format_task]

def main():
    st.title("🎥 CrewAI YouTube Processor")
    st.markdown("Multi-Agent AI system for comprehensive YouTube video analysis")
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        st.error("❌ OpenAI API key not found!")
        st.info("💡 Please add your OPENAI_API_KEY to a .env file")
        st.code("OPENAI_API_KEY=your_api_key_here")
        return
    
    st.success("🤖 CrewAI Multi-Agent System Ready!")
    
    # Show agent information
    with st.expander("🔍 Meet Your AI Agents", expanded=False):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 📊 Content Analyzer")
            st.write("• Identifies main topics & themes")
            st.write("• Extracts key quotes")
            st.write("• Categorizes content type")
            st.write("• Assesses complexity level")
        
        with col2:
            st.markdown("### ✍️ Summary Writer")
            st.write("• Creates executive summary")
            st.write("• Writes detailed summaries")
            st.write("• Generates key takeaways")
            st.write("• Provides action items")
        
        with col3:
            st.markdown("### 📋 Document Formatter")
            st.write("• Creates professional reports")
            st.write("• Formats markdown files")
            st.write("• Generates PDF documents")
            st.write("• Adds metadata & structure")
    
    # Input section
    st.header("🔗 Enter YouTube Video URL")
    video_url = st.text_input("YouTube URL:", placeholder="https://www.youtube.com/watch?v=...")
    
    # Test videos
    st.subheader("🎯 Recommended Test Videos")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🧠 Neural Networks Explained"):
            video_url = "https://www.youtube.com/watch?v=aircAruvnKk"
        if st.button("💡 Do Schools Kill Creativity?"):
            video_url = "https://www.youtube.com/watch?v=iG9CE55wbtY"
    
    with col2:
        if st.button("🌐 How the Internet Works"):
            video_url = "https://www.youtube.com/watch?v=kBXQZMmiA4s"
        if st.button("🚀 The Future of AI"):
            video_url = "https://www.youtube.com/watch?v=8nt3edWLgIg"
    
    # Process button
    if st.button("🚀 Launch CrewAI Analysis", type="primary") and video_url:
        if not extract_video_id(video_url):
            st.error("❌ Invalid YouTube URL format")
            return
        
        with st.spinner("🤖 CrewAI agents are working..."):
            try:
                # Initialize LLM and agents
                llm = get_llm()
                content_analyzer, summary_writer, document_formatter = create_agents(llm)
                
                # Create tasks
                tasks = create_tasks(video_url, content_analyzer, summary_writer, document_formatter)
                
                # Create crew
                crew = Crew(
                    agents=[content_analyzer, summary_writer, document_formatter],
                    tasks=tasks,
                    process=Process.sequential,
                    verbose=True
                )
                
                # Execute the crew
                st.info("🔄 Content Analyzer extracting and analyzing transcript...")
                result = crew.kickoff()
                
                st.success("✅ CrewAI analysis complete!")
                
                # Display results
                st.header("📊 Analysis Results")
                
                # Show the final result
                if result:
                    st.markdown("### 🎯 Final Report")
                    st.markdown(result)
                
                # Download section
                st.header("📥 Download Generated Files")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if os.path.exists("analysis_report.md"):
                        with open("analysis_report.md", "r", encoding="utf-8") as f:
                            st.download_button(
                                label="📊 Analysis Report.md",
                                data=f.read(),
                                file_name="analysis_report.md",
                                mime="text/markdown"
                            )
                
                with col2:
                    if os.path.exists("summary_report.md"):
                        with open("summary_report.md", "r", encoding="utf-8") as f:
                            st.download_button(
                                label="📋 Summary Report.md",
                                data=f.read(),
                                file_name="summary_report.md",
                                mime="text/markdown"
                            )
                
                with col3:
                    if os.path.exists("video_analysis.pdf"):
                        with open("video_analysis.pdf", "rb") as f:
                            st.download_button(
                                label="📄 Analysis Report.pdf",
                                data=f.read(),
                                file_name="video_analysis.pdf",
                                mime="application/pdf"
                            )
                
                # Show file contents in expandable sections
                if os.path.exists("analysis_report.md"):
                    with st.expander("📊 View Content Analysis", expanded=False):
                        with open("analysis_report.md", "r", encoding="utf-8") as f:
                            st.markdown(f.read())
                
                if os.path.exists("summary_report.md"):
                    with st.expander("📋 View Summary Report", expanded=True):
                        with open("summary_report.md", "r", encoding="utf-8") as f:
                            st.markdown(f.read())
                            
            except Exception as e:
                st.error(f"❌ Error during processing: {str(e)}")
                st.info("💡 Try with a different video or check your API key")
    
    # Instructions
    with st.expander("ℹ️ Setup Instructions & Requirements", expanded=False):
        st.markdown("""
        ### 🛠️ Required Installation:
        
        ```bash
        pip install streamlit crewai crewai-tools langchain-openai
        pip install youtube-transcript-api yt-dlp beautifulsoup4
        pip install reportlab python-dotenv requests
        ```
        
        ### 🔑 Environment Setup:
        
        Create a `.env` file in your project directory:
        ```
        OPENAI_API_KEY=your_openai_api_key_here
        ```
        
        ### 🎯 What CrewAI Provides:
        
        **Enhanced Analysis:**
        - Multi-agent collaboration for better results
        - Specialized roles for different aspects
        - Sequential processing with context sharing
        
        **Professional Outputs:**
        - Content analysis with themes and complexity
        - Multiple summary formats (executive, detailed, takeaways)
        - Professional PDF and markdown reports
        - Metadata and structured formatting
        
        ### ⚡ Performance Notes:
        
        - Processing takes 2-5 minutes per video
        - Uses GPT-3.5-turbo for cost efficiency
        - Each agent builds on previous agent's work
        - Automatic retry and error handling
        """)

if __name__ == "__main__":
    main()