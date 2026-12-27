terraform {
  required_version = ">= 1.7"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  backend "local" {}
}

provider "aws" {
  region              = var.region
  allowed_account_ids = [var.account_id]
}

variable "region" {
  type    = string
  default = "eu-west-3"
}

variable "account_id" {
  type = string
}

variable "instance_id" {
  type = string
}

variable "ami_id" {
  type = string
}

variable "subnet_id" {
  type = string
}

variable "vpc_id" {
  type = string
}

variable "security_group_id" {
  type = string
}

variable "rule_ids" {
  type = object({
    ssh    = string
    http   = string
    https  = string
    egress = string
  })
}

locals {
  name      = "vache-id"
  wake_name = "${local.name}-wake"
  web_ports = { ssh = 22, http = 80, https = 443 }
}

resource "aws_instance" "app" {
  ami                                  = var.ami_id
  instance_type                        = "t4g.small"
  subnet_id                            = var.subnet_id
  associate_public_ip_address          = true
  key_name                             = local.name
  vpc_security_group_ids               = [aws_security_group.app.id]
  instance_initiated_shutdown_behavior = "stop"

  metadata_options {
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  root_block_device {
    delete_on_termination = true
    encrypted             = false
    volume_type           = "gp3"
    volume_size           = 16
    iops                  = 3000
    throughput            = 125
    tags                  = { Name = local.name }
  }

  tags = { Name = local.name }

  lifecycle {
    prevent_destroy = true
    # Bootstrapping predates Terraform. The wake page and CLI switch instance type for boost mode.
    ignore_changes = [instance_type, user_data]
  }
}

resource "aws_security_group" "app" {
  name        = local.name
  description = "Vache ID web and SSH"
  vpc_id      = var.vpc_id

  lifecycle {
    prevent_destroy = true
  }
}

resource "aws_vpc_security_group_ingress_rule" "app" {
  for_each = local.web_ports

  security_group_id = aws_security_group.app.id
  ip_protocol       = "tcp"
  from_port         = each.value
  to_port           = each.value
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_egress_rule" "app" {
  security_group_id = aws_security_group.app.id
  ip_protocol       = "-1"
  cidr_ipv4         = "0.0.0.0/0"
}
