from model import build_mtl_model
import os

def main():
    if not os.path.exists('results'):
        os.makedirs('results')
        
    full_model, backbone = build_mtl_model()
    
    with open('results/model_architecture.txt', 'w', encoding='utf-8') as f:
        f.write("=== SHARED BACKBONE SUMMARY ===\n")
        backbone.summary(print_fn=lambda x: f.write(x + '\n'))
        f.write("\n\n=== FULL MULTI-TASK MODEL SUMMARY ===\n")
        full_model.summary(print_fn=lambda x: f.write(x + '\n'))

    print("Model summaries saved to results/model_architecture.txt")
    print("=== Full Model Summary ===")
    full_model.summary()

if __name__ == "__main__":
    main()
