# 🚀 Quick Start Guide - Fraud Detection Engine

This guide will help you set up and run the AI-based fraud detection system in under 10 minutes.

## ⚡ Prerequisites Checklist

Before starting, ensure you have:
- [ ] Python 3.8 or higher installed
- [ ] pip package manager
- [ ] Internet connection (for downloading dataset)
- [ ] 4GB+ RAM
- [ ] 1GB+ free disk space

## 📥 Step 1: Get the Dataset

### Download from Kaggle
1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Click "Download" (you may need to create a free Kaggle account)
3. Extract `creditcard.csv` from the downloaded zip file
4. Place `creditcard.csv` in your project folder

**Dataset Info:**
- Size: ~150 MB
- Rows: 284,807 transactions
- Columns: 31 features

## 🔧 Step 2: Install Dependencies

Open terminal/command prompt in project folder and run:

```bash
pip install -r requirements.txt
```

This installs:
- pandas, numpy (data processing)
- scikit-learn (machine learning)
- streamlit (web interface)
- matplotlib, seaborn, plotly (visualizations)

**Expected time:** 2-3 minutes

## 🎯 Step 3: Train the Model

### Option A: Using Jupyter Notebook (Recommended for learning)

```bash
jupyter notebook Fraud_Detection_Enhanced.ipynb
```

Then:
1. Click "Kernel" → "Restart & Run All"
2. Wait for all cells to execute (~5-10 minutes)
3. Model will be saved as `fraud_pipeline.pkl`

### Option B: Using Python Script (Faster)

```bash
python train_model.py
```

This will:
- Load and analyze the dataset
- Train Logistic Regression and Random Forest
- Evaluate both models
- Save the best model automatically

**Expected time:** 5-10 minutes

## 🎨 Step 4: Run the Web App

### Basic Version
```bash
streamlit run app.py
```

### Enhanced Version (Recommended)
```bash
streamlit run app_enhanced.py
```

Your browser should automatically open to `http://localhost:8501`

## 🧪 Step 5: Test the System

### Single Transaction Test
1. In the app, select "Single Transaction" mode
2. Upload `creditcard.csv`
3. Try different row indices (e.g., 0, 100, 500)
4. Click "Analyze Transaction"
5. View fraud probability and risk assessment

### Batch Analysis Test
1. Select "Batch Analysis" mode
2. Upload `creditcard.csv`
3. Set sample size (start with 100)
4. Click "Run Batch Analysis"
5. View statistics and download results

## ✅ Verification Checklist

After setup, verify everything works:

- [ ] Dataset loaded without errors
- [ ] Model training completed successfully
- [ ] `fraud_pipeline.pkl` file created
- [ ] Streamlit app opens in browser
- [ ] Can upload CSV and see predictions
- [ ] Predictions are real (not hard-coded)

## 🐛 Common Issues & Solutions

### Issue: "creditcard.csv not found"
**Solution:** Ensure the CSV file is in the same folder as your scripts

### Issue: "Module not found" errors
**Solution:** Run `pip install -r requirements.txt` again

### Issue: "Streamlit command not found"
**Solution:** Try `python -m streamlit run app_enhanced.py`

### Issue: Training takes too long
**Solution:** For faster training, reduce `n_estimators` from 300 to 100 in `train_model.py`

### Issue: Out of memory error
**Solution:** Close other applications or use a smaller sample of data

## 📊 What You Should See

### After Training
```
✓ Dataset loaded: 284,807 rows × 31 columns
✓ Model trained successfully
ROC-AUC: 0.9750
PR-AUC: 0.8600
✓ Model saved: fraud_pipeline.pkl
```

### In Streamlit App
- Clean, professional interface
- Upload functionality working
- Real-time predictions appearing
- Fraud probability gauge showing
- Risk level indicators (High/Medium/Low)

## 🎓 For Your Viva/Presentation

Be ready to explain:

1. **Dataset**: 
   - Imbalanced (0.17% fraud)
   - 30 features (Time, Amount, V1-V28)
   - PCA-transformed for privacy

2. **Model**:
   - Random Forest with 300 trees
   - Balanced class weights
   - Pipeline includes preprocessing

3. **Metrics**:
   - ROC-AUC: 0.97+ (excellent discrimination)
   - High recall: catches most fraud
   - Balanced precision: low false alarms

4. **Deployment**:
   - Streamlit web interface
   - Real-time ML inference
   - Scalable architecture

## 📚 Files You Need

**Essential:**
- `creditcard.csv` (dataset)
- `fraud_pipeline.pkl` (trained model)
- `app_enhanced.py` (web interface)

**For Development:**
- `Fraud_Detection_Enhanced.ipynb` (training notebook)
- `train_model.py` (training script)
- `requirements.txt` (dependencies)

**Documentation:**
- `README.md` (full documentation)
- `QUICKSTART.md` (this file)

## ⏱️ Total Setup Time

| Step | Time |
|------|------|
| Download dataset | 2 min |
| Install dependencies | 3 min |
| Train model | 8 min |
| Run app | 1 min |
| **Total** | **~15 min** |

## 🎉 Next Steps

Once everything is working:

1. **Experiment**: Try different thresholds, compare models
2. **Customize**: Modify the Streamlit UI to your liking
3. **Extend**: Add new features like SHAP explanations
4. **Document**: Add screenshots to your report
5. **Practice**: Be ready to demo live during viva

## 💡 Pro Tips

- **Save screenshots** of your results for the report
- **Note down metrics** for documentation
- **Test edge cases** (very high/low amounts)
- **Understand each metric** (precision vs recall)
- **Prepare to explain** any code section

## 📞 Need Help?

If you get stuck:
1. Check error messages carefully
2. Verify all files are in correct locations
3. Ensure Python version is 3.8+
4. Try restarting Jupyter kernel or terminal
5. Refer to README.md for detailed documentation

## ✨ Success Indicators

You're ready for submission/viva when:
- ✅ Model trains without errors
- ✅ Predictions are accurate (not random)
- ✅ Streamlit app runs smoothly
- ✅ You can explain the workflow
- ✅ Screenshots/results documented
- ✅ Confident in model performance

---

**Good luck with your project! 🚀**

Remember: The goal is to demonstrate understanding of AI concepts, not to build a production system. Focus on learning and explaining your work clearly.
