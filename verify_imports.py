import os
import sys
import importlib

def verify_imports(start_dir):
    print(f"Verifying imports in {start_dir}...")
    error_count = 0
    for root, dirs, files in os.walk(start_dir):
        for file in files:
            if file.endswith('.py') and file != '__init__.py':
                # Construct module path
                rel_path = os.path.relpath(os.path.join(root, file), os.getcwd())
                module_name = rel_path.replace(os.sep, '.').replace('.py', '')
                
                try:
                    print(f"Importing {module_name}...", end=' ')
                    importlib.import_module(module_name)
                    print("OK")
                except Exception as e:
                    print(f"FAILED: {e}")
                    error_count += 1
    return error_count

if __name__ == "__main__":
    sys.path.append(os.getcwd())
    errors = 0
    errors += verify_imports('modules')
    errors += verify_imports('utils')
    errors += verify_imports('datasets')
    
    if errors == 0:
        print("\nAll modules imported successfully!")
    else:
        print(f"\nFound {errors} import errors.")
        sys.exit(1)
