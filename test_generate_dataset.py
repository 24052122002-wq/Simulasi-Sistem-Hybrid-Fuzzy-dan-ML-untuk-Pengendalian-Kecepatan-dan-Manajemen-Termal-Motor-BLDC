from src.generate_dataset import DatasetGenerator

print()

print("=" * 70)
print("TEST DATASET GENERATOR")
print("=" * 70)

# =====================================================
# Create Generator
# =====================================================

generator = DatasetGenerator()

# =====================================================
# Generate Dataset
# =====================================================

dataset = generator.generate_dataset(

    n_sample=5000,

    random_state=42

)

# =====================================================
# Summary
# =====================================================

generator.summary()

# =====================================================
# Save Dataset
# =====================================================

generator.save_dataset(

    "output/dataset/dataset.csv"

)

# =====================================================
# Object Test
# =====================================================

print()

print(generator)

print()

print("Jumlah Sampel :", len(generator))

print()

print("=" * 70)
print("TEST SELESAI")
print("=" * 70)