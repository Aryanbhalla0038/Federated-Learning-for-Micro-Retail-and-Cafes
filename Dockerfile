# Use Python 3.10 as the base image
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# Install git and required C++ compilers for llama-cpp-python
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    cmake \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy your project files into the container
COPY . /app/

# Upgrade pip and install the project with all extras
RUN python -m pip install --upgrade pip
RUN pip install --no-cache-dir -e .[dev,ocr,edge]

# Expose the port the API runs on
EXPOSE 8000

# Command to run the API when the container starts
CMD ["uvicorn", "chat2stock.api:app", "--host", "0.0.0.0", "--port", "8000"]