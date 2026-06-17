import os
structure={
    "data/raw":[],
    "data/processed":[],
    "notebooks":[],
    "src":[
        "__init__.py",
        "train.py",
        "evaluate.py",
        "preprocess.py",
        "infer.py",
        "data_ingestion.py"
    ],
    "api":["main.py","cache.py"],
    "models":[],
    "configs":["train_config.yaml"],
    "mlflows":[],
    "pipelines":["kubeflow_pipeline.py"],
    "monitoring":["drift.py","metrics.py"],
    "infra/k8s":[],
    "infra/aws":[],
    "tests":["__init__.py","test_api.py","test_model.py"],
    "dvc":[],
    "feature_store":["features.py"],
}

root_files=[
    "README.md",
    "requirements.txt",
    "Dockerfile",
    "docker-compose.yml",
    ".env",
]

def create_structure():
    print("Creating Project Structure...")
    for folder,files in structure.items():
        os.makedirs(folder,exist_ok=True)
        print(f"Folder Created:{folder}")

        if not files :
            gitkeep=os.path.join(folder, ".gitkeep")
            with open(gitkeep,"w") as f:
                f.write("")
        for file in files :
            filepath =os.path.join(folder,file)
            with open(filepath,"w") as f:
                f.write(f"#{file}\n")
            print(f"created file:{filepath}")
    for file in root_files:
        with open(file,"w") as f:
            f.write(f"#{file}\n")
        print(f"Created root file:{file}")
    print("\n Project Structure created")


if __name__=="__main__":
    create_structure()
