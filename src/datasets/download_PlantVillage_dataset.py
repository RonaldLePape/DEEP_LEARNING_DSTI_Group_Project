import subprocess
import os

def check_dvc_installed():
    try:
        subprocess.run(['dvc', '--version'], check=True, capture_output=True)
        return True
    except Exception:
        return False

def check_aws_credentials():
    home = os.path.expanduser("~")
    credentials_path = os.path.join(home, ".aws", "credentials")
    return os.path.isfile(credentials_path)

# Pull data using DVC
def dvc_pull_data(profile="default"):
    print(f"dvc pull... (using AWS profile: {profile})")

    env = os.environ.copy()
    env["AWS_PROFILE"] = "admin_victor" # Specify your AWS profile name here
    env["AWS_REGION"] = "eu-west-3"    # Optional specify your AWS region here

    result = subprocess.run(["dvc", "pull","data/PlantVillage.dvc"], 
                            capture_output=True, 
                            text=True, 
                            env = env) # Only pull PlantVillage dataset
    if result.returncode != 0:
        print("Errror during the pull :")
        print(result.stderr)
    else:
        print("PlantVillage dataset pulled successfully.")

if __name__ == "__main__":
    if not check_dvc_installed():
        print("You need to install DVC (Data Version Control) to run this script." 
              "More information on the Readme: Accessing the S3 bucket")
    else:
        if not check_aws_credentials():
            print("Credentials AWS not found. "
                  "More information on the Readme: Accessing the S3 bucket")
        else:
            dvc_pull_data()
