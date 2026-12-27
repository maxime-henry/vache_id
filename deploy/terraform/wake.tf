resource "aws_iam_role" "wake" {
  name = local.wake_name
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "wake" {
  name = local.wake_name
  role = aws_iam_role.wake.name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["ec2:StartInstances", "ec2:StopInstances", "ec2:ModifyInstanceAttribute"]
        Resource = aws_instance.app.arn
      },
      {
        Effect   = "Allow"
        Action   = "ec2:DescribeInstances"
        Resource = "*"
      },
      {
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.wake.arn}:*"
      }
    ]
  })
}

resource "aws_cloudwatch_log_group" "wake" {
  name              = "/aws/lambda/${local.wake_name}"
  retention_in_days = 7
}

resource "aws_lambda_function" "wake" {
  function_name = local.wake_name
  role          = aws_iam_role.wake.arn
  runtime       = "python3.13"
  architectures = ["arm64"]
  handler       = "lambda_function.handler"
  memory_size   = 128
  timeout       = 300
  filename      = "${path.module}/wake.zip"

  lifecycle {
    prevent_destroy = true
    # aws.ps1 wake still applies the GitHub release ZIP and settings, including the password hash.
    ignore_changes = [filename, source_code_hash, environment]
  }
}

resource "aws_lambda_function_url" "wake" {
  function_name      = aws_lambda_function.wake.function_name
  authorization_type = "NONE"

  lifecycle {
    prevent_destroy = true
  }
}

resource "aws_lambda_permission" "url" {
  statement_id           = "public-url"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.wake.function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "invoke_via_url" {
  statement_id             = "public-url-invoke"
  action                   = "lambda:InvokeFunction"
  function_name            = aws_lambda_function.wake.function_name
  principal                = "*"
  invoked_via_function_url = true
}
