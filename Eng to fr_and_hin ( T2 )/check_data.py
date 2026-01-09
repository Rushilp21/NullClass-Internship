"""
Quick script to verify your CSV data files before training
"""
import pandas as pd
import os

def check_csv(filepath):
    print(f"\n{'='*60}")
    print(f"Checking: {filepath}")
    print('='*60)
    
    if not os.path.exists(filepath):
        print(f"❌ ERROR: File not found!")
        return False
    
    try:
        # Try reading with tab separator (ManyThings format)
        df = pd.read_csv(filepath, sep='\t', header=None, nrows=10)
        print(f"✅ File loaded successfully!")
        print(f"   Total columns: {len(df.columns)}")
        print(f"   File size: {os.path.getsize(filepath) / (1024*1024):.2f} MB")
        print(f"\nFirst 5 rows preview:")
        print(df.head())
        return True
    except Exception as e:
        print(f"❌ ERROR reading file: {e}")
        return False

if __name__ == "__main__":
    print("\n🔍 DATA FILE VERIFICATION")
    print("="*60)
    
    french_ok = check_csv('eng_french.csv')
    hindi_ok = check_csv('eng_hindi.csv')
    
    print(f"\n{'='*60}")
    print("SUMMARY:")
    print(f"  French dataset: {'✅ Ready' if french_ok else '❌ Not ready'}")
    print(f"  Hindi dataset:  {'✅ Ready' if hindi_ok else '❌ Not ready'}")
    print('='*60)
    
    if french_ok and hindi_ok:
        print("\n✅ All datasets are ready for training!")
        print("\nTo train the models, run:")
        print("   python train_dual_model.py")
    else:
        print("\n❌ Please fix the dataset issues before training.")
