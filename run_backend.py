#!/usr/bin/env python3
"""
Startup script for Medical AI Logistic Regression Backend
Initializes database, generates sample data, and starts the server
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = [
        'flask',
        'flask_sqlalchemy', 
        'flask_cors',
        'numpy',
        'pandas',
        'sklearn',
        'matplotlib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Installing missing packages...")
        
        try:
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install', '-r', 'requirements_backend.txt'
            ])
            print("✅ Dependencies installed successfully!")
        except subprocess.CalledProcessError:
            print("❌ Failed to install dependencies. Please install manually:")
            print("   pip install -r requirements_backend.txt")
            return False
    
    return True

def initialize_database():
    """Initialize the database and create tables"""
    print("\n🗄️  Initializing database...")
    
    try:
        from app import app, db
        
        with app.app_context():
            db.create_all()
            print("✅ Database tables created successfully!")
            return True
    except Exception as e:
        print(f"❌ Error initializing database: {e}")
        return False

def generate_sample_data():
    """Generate sample data for testing"""
    print("\n📊 Generating sample data...")
    
    try:
        from data_generator import MedicalDataGenerator
        
        generator = MedicalDataGenerator()
        generator.run_full_generation(100)  # Generate 100 sample patients
        
        print("✅ Sample data generated successfully!")
        return True
    except Exception as e:
        print(f"❌ Error generating sample data: {e}")
        return False

def train_model():
    """Train the logistic regression model"""
    print("\n🤖 Training medical AI model...")
    
    try:
        from app import app, medical_model
        
        with app.app_context():
            metrics = medical_model.train_model()
            
            if metrics:
                print("✅ Model trained successfully!")
                print(f"   Accuracy: {metrics['accuracy']:.3f}")
                print(f"   Precision: {metrics['precision']:.3f}")
                print(f"   Recall: {metrics['recall']:.3f}")
                print(f"   AUC: {metrics['auc_score']:.3f}")
                return True
            else:
                print("❌ Failed to train model")
                return False
    except Exception as e:
        print(f"❌ Error training model: {e}")
        return False

def start_server():
    """Start the Flask development server"""
    print("\n🚀 Starting Flask development server...")
    print("   Server will be available at: http://localhost:5000")
    print("   API documentation: http://localhost:5000/api/health")
    print("   Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        from app import app
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"❌ Error starting server: {e}")

def show_api_endpoints():
    """Display available API endpoints"""
    print("\n📋 Available API Endpoints:")
    print("-" * 40)
    endpoints = [
        ("GET  /api/health", "Health check"),
        ("POST /api/train-model", "Train the model"),
        ("POST /api/predict", "Predict diabetes risk"),
        ("GET  /api/patients", "Get all patients"),
        ("GET  /api/patients/<id>", "Get specific patient"),
        ("GET  /api/model/coefficients", "Get model coefficients"),
        ("GET  /api/model/performance", "Get model performance"),
        ("GET  /api/statistics", "Get database statistics")
    ]
    
    for endpoint, description in endpoints:
        print(f"   {endpoint:<25} - {description}")

def main():
    """Main startup function"""
    print("🧬 Medical AI Logistic Regression Backend")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Initialize database
    if not initialize_database():
        return
    
    # Generate sample data
    if not generate_sample_data():
        return
    
    # Train model
    if not train_model():
        return
    
    # Show API endpoints
    show_api_endpoints()
    
    # Start server
    start_server()

if __name__ == "__main__":
    main() 