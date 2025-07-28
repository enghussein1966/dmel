#!/usr/bin/env python3
"""
Data Generator for Medical AI Logistic Regression
Generates synthetic medical data for testing and demonstration
"""

import numpy as np
import pandas as pd
import sqlite3
from datetime import datetime, timedelta
import json
import random
from typing import List, Dict

class MedicalDataGenerator:
    def __init__(self, db_path: str = 'medical_ai.db'):
        self.db_path = db_path
        self.connection = None
        
    def connect(self):
        """Connect to the database"""
        try:
            self.connection = sqlite3.connect(self.db_path)
            print(f"Connected to database: {self.db_path}")
            return True
        except Exception as e:
            print(f"Error connecting to database: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from the database"""
        if self.connection:
            self.connection.close()
            print("Disconnected from database")
    
    def create_tables(self):
        """Create database tables if they don't exist"""
        try:
            cursor = self.connection.cursor()
            
            # Create patients table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS patients (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT UNIQUE NOT NULL,
                    age INTEGER NOT NULL,
                    glucose REAL NOT NULL,
                    bmi REAL NOT NULL,
                    blood_pressure REAL NOT NULL,
                    smoking BOOLEAN NOT NULL,
                    family_history BOOLEAN NOT NULL,
                    diabetes_probability REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create model_performance table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS model_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    accuracy REAL NOT NULL,
                    precision REAL NOT NULL,
                    recall REAL NOT NULL,
                    f1_score REAL NOT NULL,
                    auc_score REAL NOT NULL,
                    training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create model_coefficients table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS model_coefficients (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    feature_name TEXT NOT NULL,
                    coefficient REAL NOT NULL,
                    odds_ratio REAL NOT NULL
                )
            ''')
            
            # Create audit_log table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    details TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            self.connection.commit()
            print("Database tables created successfully")
            return True
            
        except Exception as e:
            print(f"Error creating tables: {e}")
            return False
    
    def generate_patient_data(self, n_patients: int = 100) -> List[Dict]:
        """Generate synthetic patient data"""
        np.random.seed(42)
        
        patients = []
        
        for i in range(n_patients):
            # Generate realistic patient data
            age = int(np.random.normal(55, 15))
            age = max(18, min(100, age))  # Clamp to realistic range
            
            glucose = np.random.normal(120, 30)
            glucose = max(70, min(400, glucose))  # Clamp to realistic range
            
            bmi = np.random.normal(28, 5)
            bmi = max(15, min(50, bmi))  # Clamp to realistic range
            
            blood_pressure = np.random.normal(140, 20)
            blood_pressure = max(90, min(200, blood_pressure))  # Clamp to realistic range
            
            smoking = bool(np.random.binomial(1, 0.3))
            family_history = bool(np.random.binomial(1, 0.4))
            
            # Calculate diabetes risk based on medical relationships
            risk_score = (
                0.05 * age + 
                0.02 * glucose + 
                0.08 * bmi + 
                0.01 * blood_pressure + 
                0.5 * smoking + 
                0.8 * family_history - 8.5
            )
            
            # Convert to probability using sigmoid function
            probability = 1 / (1 + np.exp(-risk_score))
            
            # Determine risk level
            if probability >= 0.7:
                risk_level = 'HIGH RISK'
            elif probability >= 0.4:
                risk_level = 'MEDIUM RISK'
            else:
                risk_level = 'LOW RISK'
            
            # Generate patient ID
            patient_id = f"P{datetime.now().strftime('%Y%m%d')}{i+1:04d}"
            
            patient = {
                'patient_id': patient_id,
                'age': age,
                'glucose': round(glucose, 1),
                'bmi': round(bmi, 1),
                'blood_pressure': round(blood_pressure, 1),
                'smoking': smoking,
                'family_history': family_history,
                'diabetes_probability': round(probability, 3),
                'risk_level': risk_level,
                'prediction_date': datetime.now() - timedelta(days=random.randint(0, 30))
            }
            
            patients.append(patient)
        
        return patients
    
    def insert_patients(self, patients: List[Dict]) -> bool:
        """Insert patients into database"""
        try:
            cursor = self.connection.cursor()
            
            for patient in patients:
                cursor.execute('''
                    INSERT INTO patients (
                        patient_id, age, glucose, bmi, blood_pressure,
                        smoking, family_history, diabetes_probability, risk_level, prediction_date
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    patient['patient_id'],
                    patient['age'],
                    patient['glucose'],
                    patient['bmi'],
                    patient['blood_pressure'],
                    patient['smoking'],
                    patient['family_history'],
                    patient['diabetes_probability'],
                    patient['risk_level'],
                    patient['prediction_date']
                ))
            
            self.connection.commit()
            print(f"Inserted {len(patients)} patients into database")
            return True
            
        except Exception as e:
            print(f"Error inserting patients: {e}")
            return False
    
    def generate_model_performance(self, model_version: str = 'v1.0') -> Dict:
        """Generate synthetic model performance metrics"""
        # Generate realistic performance metrics
        accuracy = np.random.normal(0.85, 0.05)
        accuracy = max(0.7, min(0.95, accuracy))
        
        precision = np.random.normal(0.82, 0.08)
        precision = max(0.65, min(0.95, precision))
        
        recall = np.random.normal(0.88, 0.06)
        recall = max(0.7, min(0.95, recall))
        
        f1_score = 2 * (precision * recall) / (precision + recall)
        
        auc_score = np.random.normal(0.89, 0.04)
        auc_score = max(0.75, min(0.95, auc_score))
        
        return {
            'model_version': model_version,
            'accuracy': round(accuracy, 3),
            'precision': round(precision, 3),
            'recall': round(recall, 3),
            'f1_score': round(f1_score, 3),
            'auc_score': round(auc_score, 3),
            'training_date': datetime.now()
        }
    
    def generate_model_coefficients(self, model_version: str = 'v1.0') -> List[Dict]:
        """Generate synthetic model coefficients"""
        feature_names = ['Intercept', 'Age', 'Glucose', 'BMI', 'Blood_Pressure', 'Smoking', 'Family_History']
        
        # Realistic coefficients based on medical knowledge
        coefficients = [
            {'feature': 'Intercept', 'coef': -8.5, 'odds_ratio': 0.0002},
            {'feature': 'Age', 'coef': 0.05, 'odds_ratio': 1.051},
            {'feature': 'Glucose', 'coef': 0.02, 'odds_ratio': 1.020},
            {'feature': 'BMI', 'coef': 0.08, 'odds_ratio': 1.083},
            {'feature': 'Blood_Pressure', 'coef': 0.01, 'odds_ratio': 1.010},
            {'feature': 'Smoking', 'coef': 0.5, 'odds_ratio': 1.649},
            {'feature': 'Family_History', 'coef': 0.8, 'odds_ratio': 2.226}
        ]
        
        result = []
        for coef_data in coefficients:
            result.append({
                'model_version': model_version,
                'feature_name': coef_data['feature'],
                'coefficient': coef_data['coef'],
                'odds_ratio': coef_data['odds_ratio']
            })
        
        return result
    
    def insert_model_data(self, performance: Dict, coefficients: List[Dict]) -> bool:
        """Insert model performance and coefficients"""
        try:
            cursor = self.connection.cursor()
            
            # Insert performance
            cursor.execute('''
                INSERT INTO model_performance (
                    model_version, accuracy, precision, recall, f1_score, auc_score, training_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                performance['model_version'],
                performance['accuracy'],
                performance['precision'],
                performance['recall'],
                performance['f1_score'],
                performance['auc_score'],
                performance['training_date']
            ))
            
            # Insert coefficients
            for coef in coefficients:
                cursor.execute('''
                    INSERT INTO model_coefficients (
                        model_version, feature_name, coefficient, odds_ratio
                    ) VALUES (?, ?, ?, ?)
                ''', (
                    coef['model_version'],
                    coef['feature_name'],
                    coef['coefficient'],
                    coef['odds_ratio']
                ))
            
            self.connection.commit()
            print("Model performance and coefficients inserted successfully")
            return True
            
        except Exception as e:
            print(f"Error inserting model data: {e}")
            return False
    
    def generate_demographic_data(self) -> Dict:
        """Generate demographic statistics"""
        cursor = self.connection.cursor()
        
        # Get age distribution
        cursor.execute('''
            SELECT 
                CASE 
                    WHEN age < 30 THEN '18-29'
                    WHEN age < 40 THEN '30-39'
                    WHEN age < 50 THEN '40-49'
                    WHEN age < 60 THEN '50-59'
                    WHEN age < 70 THEN '60-69'
                    ELSE '70+'
                END as age_group,
                COUNT(*) as count
            FROM patients 
            GROUP BY age_group
        ''')
        
        age_distribution = dict(cursor.fetchall())
        
        # Get risk level distribution
        cursor.execute('''
            SELECT risk_level, COUNT(*) as count
            FROM patients 
            GROUP BY risk_level
        ''')
        
        risk_distribution = dict(cursor.fetchall())
        
        # Get average metrics by risk level
        cursor.execute('''
            SELECT 
                risk_level,
                AVG(age) as avg_age,
                AVG(glucose) as avg_glucose,
                AVG(bmi) as avg_bmi,
                AVG(blood_pressure) as avg_bp,
                AVG(diabetes_probability) as avg_probability
            FROM patients 
            GROUP BY risk_level
        ''')
        
        risk_metrics = {}
        for row in cursor.fetchall():
            risk_metrics[row[0]] = {
                'avg_age': round(row[1], 1),
                'avg_glucose': round(row[2], 1),
                'avg_bmi': round(row[3], 1),
                'avg_blood_pressure': round(row[4], 1),
                'avg_probability': round(row[5], 3)
            }
        
        return {
            'age_distribution': age_distribution,
            'risk_distribution': risk_distribution,
            'risk_metrics': risk_metrics
        }
    
    def export_to_csv(self, filename: str = 'medical_data.csv') -> bool:
        """Export patient data to CSV"""
        try:
            query = "SELECT * FROM patients"
            df = pd.read_sql_query(query, self.connection)
            df.to_csv(filename, index=False)
            print(f"Data exported to {filename}")
            return True
        except Exception as e:
            print(f"Error exporting data: {e}")
            return False
    
    def create_sample_predictions(self, n_samples: int = 50) -> List[Dict]:
        """Create sample predictions for API testing"""
        samples = []
        
        for i in range(n_samples):
            # Generate realistic test cases
            age = random.randint(25, 75)
            glucose = random.uniform(80, 250)
            bmi = random.uniform(18, 40)
            blood_pressure = random.uniform(100, 180)
            smoking = random.choice([True, False])
            family_history = random.choice([True, False])
            
            sample = {
                'age': age,
                'glucose': round(glucose, 1),
                'bmi': round(bmi, 1),
                'blood_pressure': round(blood_pressure, 1),
                'smoking': smoking,
                'family_history': family_history
            }
            
            samples.append(sample)
        
        return samples
    
    def run_full_generation(self, n_patients: int = 200):
        """Run complete data generation process"""
        print("=== Medical Data Generation ===")
        
        if not self.connect():
            return
        
        try:
            # Create tables first
            print("\n0. Creating database tables...")
            self.create_tables()
            
            # Generate and insert patients
            print(f"\n1. Generating {n_patients} patient records...")
            patients = self.generate_patient_data(n_patients)
            self.insert_patients(patients)
            
            # Generate and insert model data
            print("\n2. Generating model performance data...")
            performance = self.generate_model_performance()
            coefficients = self.generate_model_coefficients()
            self.insert_model_data(performance, coefficients)
            
            # Generate demographics
            print("\n3. Generating demographic statistics...")
            demographics = self.generate_demographic_data()
            
            print("\n=== Demographic Summary ===")
            print("Age Distribution:")
            for age_group, count in demographics['age_distribution'].items():
                print(f"  {age_group}: {count} patients")
            
            print("\nRisk Level Distribution:")
            for risk_level, count in demographics['risk_distribution'].items():
                print(f"  {risk_level}: {count} patients")
            
            print("\nRisk Level Metrics:")
            for risk_level, metrics in demographics['risk_metrics'].items():
                print(f"  {risk_level}:")
                for metric, value in metrics.items():
                    print(f"    {metric}: {value}")
            
            # Export data
            print("\n4. Exporting data to CSV...")
            self.export_to_csv()
            
            # Create sample predictions
            print("\n5. Creating sample predictions...")
            samples = self.create_sample_predictions()
            
            with open('sample_predictions.json', 'w') as f:
                json.dump(samples, f, indent=2)
            
            print(f"Sample predictions saved to sample_predictions.json")
            
            print("\n✅ Data generation completed successfully!")
            
        except Exception as e:
            print(f"Error during data generation: {e}")
        
        finally:
            self.disconnect()

def main():
    """Main function"""
    generator = MedicalDataGenerator()
    generator.run_full_generation(200)

if __name__ == "__main__":
    main() 