import {
  to = aws_instance.app
  id = var.instance_id
}

import {
  to = aws_security_group.app
  id = var.security_group_id
}

import {
  to = aws_vpc_security_group_ingress_rule.app["ssh"]
  id = var.rule_ids.ssh
}

import {
  to = aws_vpc_security_group_ingress_rule.app["http"]
  id = var.rule_ids.http
}

import {
  to = aws_vpc_security_group_ingress_rule.app["https"]
  id = var.rule_ids.https
}

import {
  to = aws_vpc_security_group_egress_rule.app
  id = var.rule_ids.egress
}

import {
  to = aws_iam_role.wake
  id = local.wake_name
}

import {
  to = aws_iam_role_policy.wake
  id = "${local.wake_name}:${local.wake_name}"
}

import {
  to = aws_cloudwatch_log_group.wake
  id = "/aws/lambda/${local.wake_name}"
}

import {
  to = aws_lambda_function.wake
  id = local.wake_name
}

import {
  to = aws_lambda_function_url.wake
  id = local.wake_name
}

import {
  to = aws_lambda_permission.url
  id = "${local.wake_name}/public-url"
}

import {
  to = aws_lambda_permission.invoke_via_url
  id = "${local.wake_name}/public-url-invoke"
}
