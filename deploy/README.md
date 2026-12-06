# CI/CD and production EC2

## Delivery plan

1. On pull requests into main, run the Python tests from the locked dependencies, build the Docker image, and check a real prediction and Streamlit startup with a temporary test model.
2. On updates to main, run the same gate. Pass the tested image to the production job, authenticate to AWS with GitHub OIDC, and publish the image to ECR.
3. Send the image digest to one EC2 instance through Systems Manager. The instance checks the existing production model before switching containers. The pipeline succeeds after the new Streamlit service passes its HTTP health check. If it fails after the switch, it restores the previous container.

The production job serializes rollouts and checks that its commit is still at the tip of main. Model files live on EC2, are mounted read-only, and are updated independently of the app.

## Connect an existing EC2 instance

1. **Prepare EC2.** Use a Linux EC2 instance with Docker Engine, AWS CLI v2, Bash, curl, and flock. Attach an instance profile with AmazonSSMManagedInstanceCore and verify the instance is online in [Systems Manager](https://docs.aws.amazon.com/systems-manager/latest/userguide/setup-instance-permissions.html). It needs outbound access to SSM and ECR. Keep the existing HTTPS reverse proxy pointed at 127.0.0.1:8501 with WebSocket forwarding. The Docker port binds to loopback.
2. **Install the approved model.** Upload the verified CatBoost 1.2.10 bundle to the instance through an authorized channel. Put the bundle in /opt/wattoptima/models/runtime_catboost.pkl and, if used, the matching report in /opt/wattoptima/models/evaluation_report.json. The app container runs as UID and GID 10001.

   ```bash
   sudo install -d -m 0750 -o root -g 10001 /opt/wattoptima/models
   sudo install -m 0640 -o root -g 10001 /path/to/approved/runtime_catboost.pkl /opt/wattoptima/models/
   # If available, install the report from the same training run.
   sudo install -m 0640 -o root -g 10001 /path/to/approved/evaluation_report.json /opt/wattoptima/models/
   ```

   For the first cutover, make port 8501 available and resolve any unmanaged container name collision during your maintenance window. Later rollouts recognize containers created by this pipeline and can restore them if a release fails.
3. **Connect AWS and GitHub.** In GitHub, restrict the production environment to the main branch. In the AWS account, add the GitHub Actions OIDC provider once, using token.actions.githubusercontent.com and audience sts.amazonaws.com. See [GitHub’s AWS OIDC setup](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws) and [GitHub deployment environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments).

   From an authorized AWS administrator shell, set AWS_REGION, EC2_INSTANCE_ID, and EC2_ROLE_NAME to your actual values. Apply the stack in the instance’s region.

   ```bash
   aws cloudformation deploy \
     --region "$AWS_REGION" \
     --template-file deploy/production.yaml \
     --stack-name wattoptima-production-deploy \
     --capabilities CAPABILITY_NAMED_IAM \
     --parameter-overrides "ProductionInstanceId=$EC2_INSTANCE_ID" "Ec2RoleName=$EC2_ROLE_NAME"

   aws cloudformation describe-stacks \
     --region "$AWS_REGION" \
     --stack-name wattoptima-production-deploy \
     --query 'Stacks[0].Outputs' --output table
   ```

   The stack creates a private ECR repository with immutable tags, a short-lived GitHub deployment role scoped to the repository’s production environment and the specified instance, and an ECR pull policy for the existing instance profile role.
4. **Set GitHub repository variables.** Use Settings → Secrets and variables → Actions → Variables.

   | Variable | Value |
   |---|---|
   | AWS_REGION | Stack output AWSRegion |
   | AWS_DEPLOY_ROLE_ARN | Stack output AWSDeployRoleArn |
   | EC2_INSTANCE_ID | Stack output EC2InstanceId |
   | ECR_REPOSITORY | Stack output ECRRepository |
   | EC2_ARCH | Optional. Use arm64 for Graviton, or leave unset for amd64. |

5. **Run the first deployment.** Dispatch the workflow from main with `gh workflow run ci-cd.yml --ref main`, or push the next change to main. The Production EC2 rollout job reports the image digest and instance. View the site through the production proxy and run a prediction.

When the AWS repository variables are absent, CI still runs and records that the deployment was skipped in its workflow summary.

## Checks and rollback

- Run `uv run --locked --extra test python -m pytest -q` for the same test suite.
- To check a locally built image, use `bash deploy/smoke-image.sh wattoptima:local /absolute/path/to/model-directory`. The directory must contain runtime_catboost.pkl. The script checks the model and Streamlit using a temporary loopback port.
- Inspect the workflow log for the SSM command ID and the instance’s command output. For a failed rollout, check that the previous container is running with `sudo docker ps --filter name=wattoptima`.
- To roll back a healthy release intentionally, revert the application change on main. CI builds and deploys the reverted revision through the same gate.
