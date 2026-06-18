import json
import sys

def run_notebook(filepath):
    print(f"Reading notebook: {filepath}")
    with open(filepath, 'r') as f:
        nb = json.load(f)
        
    code_cells = [cell for cell in nb['cells'] if cell['cell_type'] == 'code']
    print(f"Found {len(code_cells)} code cells. Executing them sequentially...\n")
    
    # We will use a shared global dictionary so variables persist across cells
    import matplotlib
    matplotlib.use('Agg')
    globals_dict = {}
    
    for i, cell in enumerate(code_cells):
        print(f"--- Executing Cell {i+1} ---")
        code = "".join(cell['source'])
        print(f"Source preview:\n{code[:100]}...")
        
        try:
            # Execute the code block in the context of the shared globals dict
            exec(code, globals_dict)
            print(f"Cell {i+1} executed successfully.\n")
        except Exception as e:
            print(f"Error in Cell {i+1}:", file=sys.stderr)
            import traceback
            traceback.print_exc()
            sys.exit(1)
            
    print("Notebook executed top-to-bottom successfully with no errors!")

if __name__ == "__main__":
    run_notebook("CommLink_BPSK_Batch8.ipynb")
