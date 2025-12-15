# README.md

## Pipeline for Plant Disease Classification using Deep Learning

### Structure of the project

![Augmentation Visualization](Files_str.png)

*Figure: Example of data augmentation visualizations used in the project.*

## Dataset PlantVillage

The PlantVillage dataset is based on the [https://www.kaggle.com/datasets/emmarex/plantdisease] set, itself derived from the original PlantVillage dataset ([https://plantvillage.psu.edu/]).
For this proof-of-concept project, we focus on three plants simple version: Tomato, Potato, and Bell Pepper (both healthy and diseased leaves).

## Folder Naming Convention

All folders were manually renamed to use a standardized, readable format and avoid complex code-based parsing.
Each folder name is CamelCase with a single underscore (_) between the plant and disease names.
Example: PepperBell_BacterialSpot
Redundant or overly lengthy names were simplified. For instance, “Tomato_Spider_mites_Two_spotted_spider_mite” was renamed to "SpiderMites for clarity", since only one mite species is present in the dataset.

## AWS

### S3 bucket

Data is stored in an AWS S3 bucket: dsti-deeplearning-plantvillage-2025
ARN bucket: arn:aws:s3:::dsti-deeplearning-plantvillage-2025

### Accessing the S3 bucket

DVC should be installed on your machine. You can follow the instructions on the official DVC website: [https://dvc.org/doc/install]

To access the S3 bucket, you need a credential file that should be created in `.aws`:
Create a file named credentials with the following format:

```{ini}
[user#] 
aws_access_key_id = YOUR_ACCESS_KEY_ID
aws_secret_access_key = YOUR_SECRET
```

Replace [user#] with your profile name (e.g., default) and provide your actual AWS access key ID and secret access key.

Then, create a config.local file in the project repository `.dvc/` with the following content:

```{text}
['remote "storage"']
    profile = user#
```

Finally in: src/datasets/download_PlantVillage_dataset.py, modify the function `dvc_pull_data` to use your AWS profile name.

'''python
def dvc_pull_data(profile="default"):
    print(f"dvc pull... (using AWS profile: {profile})")

  env = os.environ.copy()
  env["AWS_PROFILE"] = profile # Specify your AWS profile name here
  env["AWS_REGION"] = "eu-west-3"    # Optional specify your AWS region here
'''

### EC2 Instance

An EC2 instance was created to keep MLflow running (artifact store + tracking server).

- **Instance ID**: `i-0a757f60d86bfb4d1`
- **Public IPv4**: `52.47.206.62` ==> `15.188.12.237` (Elastic IP)  
- **Private IPv4**: `172.31.41.238`
- **Elastic IP**: `15.188.12.237`
- **Instance type**: t3.micro
- **AMI**: Ubuntu Server 24.04 LTS (HVM), SSD Volume Type - `ami-0ef9bcd5dfb57b968`
- **Region**: eu-west-3 (Paris)
- **Security group**:
  - Inbound port 5000 (MLflow tracking server)
  - Inbound port 22 (SSH)

#### Connecting to the EC2 Instance

**With PuTTY**:

1. Convert `.pem` key to `.ppk` using PuTTYgen: `local/mlflow-plantvillage-key.ppk`
2. PuTTY configuration:
   - Hostname: `ubuntu@15.188.12.237`
   - Port: `22`
   - Connection > SSH > Auth > Private key file: `local/mlflow-plantvillage-key.ppk`
   - Session > Save as: `mlflow-ec2`

**PostgreSQL database** installed on EC2 as backend store for MLflow:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install postgresql postgresql-contrib -y
```

---

## MLflow Tracking Server - PlantVillage Project

**URL**: `http://15.188.12.237:5000`
**API Tracking** : `http://15.188.12.237:5000`

Accessible by:

- Admin (`admin_victor`)
- Collaborators (groups: Adm, Collaborateur)
- mlflow password: `DSTIPLANTVILLAGE`

### Python Client - Logging Runs

*Followings steps have to be done on your local machine to connect to the remote MLflow tracking server.*

**1-Prerequisites**:

```bash
pip install mlflow boto3
```

**2-Configure AWS credentials:**
*for S3 artifact storage*

```bash
aws configure --profile admin_victor
```

**3-Connect to EC2 MLflow Tracking Server with Putty SSH Tunnel:**

Open PuTTY and load the saved session `mlflow-ec2`.

```bash

nohup ./start_mlflow.sh > mlflow.log 2>&1 & # start mlflow server on EC2
ps aux | grep python3 | grep mlflow # check if mlflow server is running
pkill -f "mlflow server" # stop mlflow server
```

**4-Start MLflow server:**
On EC2 instance, in the folder where you want to store mlflow logs (e.g., /home/ubuntu/mlflow-plantvillage):*

```bash
mlflow server \
    --backend-store-uri postgresql://mlflow:PASSWORD@localhost/mlflow \
    --default-artifact-root s3://dsti-deeplearning-plantvillage-2025/mlflow-artifacts \
    --host 0.0.0.0 \
    --port 5000
```

### Infrastructure Details

- **Backend Store**: PostgreSQL 16 (stores metadata, params, metrics)
- **Artifact Store**: AWS S3 `s3://dsti-deeplearning-plantvillage-2025/mlflow-artifacts/`
- **Python**: 3.12
- **Database cluster**: `16/main`

## W&B

Create W&B account and login at: [https://wandb.ai/site](https://wandb.ai/site)

**Project name:** "MobileNetV2_PlantDisease_AugmentationSearch_final"
In Terminal within the project environment:

```bash
pip install wandb
wandb login # enter your API key
```

---

## Running web app on your PC : creating a Docker image and running it

**0-PREREQUISITES:**

- Having Docker Desktop installed

**1-DOWNLOADING FILES:**

- Download 2 files (dockerfile + web_app_gradio.py) and "model" folder in an empty folder

**2-BUILD DOCKER IMAGE:**

- Command prompt : from the folder containing dockerfile launch following command  (do not omit trailing dot !):

  ```{shell}
  docker build -t webapp:latest .
  ```

**3-RUN WEB APP:**

  ```{shell}
  docker run -p 7860:7860 webapp:latest
  ```

**CHECK RUNNING CONTAINER:**

- The following docker command will display your container

  ```{shell}
  docker ps
  ```

- Output should look like this :

  ```{shell}
  CONTAINER ID   IMAGE            COMMAND                  CREATED        STATUS        PORTS                  
  9467b85eaa63   webapp2:latest   "python web_app_grad…"   14 hours ago   Up 14 hours   0.0.0.0:7860->7860/tcp   
  ```

**5-BROWSE**:

You should be able to connect to this [LINK]

[LINK]: http://localhost:7860
