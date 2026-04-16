FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for potential ML libs
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY . .

# Ensure results and data directories exist
RUN mkdir -p results data

# Expose the port Streamlit runs on
EXPOSE 8501

# Default command launches the dashboard
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
