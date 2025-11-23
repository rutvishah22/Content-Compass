# Content Compass

**AI-Powered Social Media Analytics + Content Calendar Generator**

Content Compass is a **Streamlit-based AI tool** that analyzes your social media dataset, extracts insights, and generates a **7-day content calendar** using Google Gemini. Perfect for creators, brands, agencies, and marketers looking for **data-driven content planning**.  

---

## Features

- **Upload CSV** of your social media platform metrics  
- **Automatic preprocessing & cleaning** of data  
- **Keyword extraction** from posts  
- **Engagement insights** (top posts, day-wise performance)  
- **Visual charts** (engagement distribution, best posting day)  
- **AI-powered strategy generation** using Google Gemini  
- **Exportable 7-day content calendar** (CSV + JSON)  

---

## How It Works

1. Upload your dataset (or use the included sample CSV)  
2. Enter brand details (tone, goals, niche, audience)  
3. View analytics and visual charts  
4. Generate a **complete AI-powered 7-day content plan**  

---

## Technologies Used

- **Streamlit**  
- **Pandas, NumPy**  
- **Matplotlib**  
- **Scikit-learn**  
- **Google Gemini (google-genai)**  
- **Python 3.10+**  

---

## 📦 Installation (Local Setup)

```bash
# Clone the repository
git clone https://github.com/yourusername/content-compass
cd content-compass

# Create a virtual environment
python -m venv venv
# Activate the environment
# Mac/Linux
source venv/bin/activate
# Windows
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables

Create a `.env` file in the root folder:

```env
GEMINI_API_KEY=your-key-here

#Run the streamlit app
streamlit run app.py
```

## Deployment (Streamlit Cloud)

- Go to Streamlit Cloud
- Connect your GitHub account
- Select your content-compass repository
- Set Main file: app.py
- Choose Python version: 3.10 or 3.11
- Add your API key under Secrets:
```env
GEMINI_API_KEY=your-key-here
```

- Click Deploy 🚀

Your app is now LIVE! 🎉

## 🧩 Folder Structure
```
content-compass/
├── app.py # Main Streamlit app
├── strategy_llm.py # Gemini prompts + strategy agent
├── analytics_engine.py # Analytics + chart generation
├── data_manager.py # Cleaning + keyword extraction
├── requirements.txt # Python dependencies
├── sample_data.csv # Sample dataset
└── .env # Environment variables (API keys)
```

## Contributing

Contributions are welcome!
Feel free to open an issue or submit a pull request.


