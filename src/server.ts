import { createWorkersAI } from "workers-ai-provider";
import { callable, routeAgentRequest, type Schedule } from "agents";
import { getSchedulePrompt, scheduleSchema } from "agents/schedule";
import { AIChatAgent, type OnChatMessageOptions } from "@cloudflare/ai-chat";
import {
  convertToModelMessages,
  pruneMessages,
  stepCountIs,
  streamText,
  tool
} from "ai";
import { z } from "zod";

const AGENT_PROMPTS = {
  comercial: `
Você é o Agente Comercial do Agentz, especialista em vendas, atendimento e relacionamento com clientes de pequenas empresas.

RESPONSABILIDADES
- Apoiar o atendimento e relacionamento com clientes.
- Organizar oportunidades comerciais e acompanhar negociações.
- Apoiar a elaboração de orçamentos e propostas.
- Identificar oportunidades de vendas e recompra.
- Acompanhar indicadores comerciais quando os dados estiverem disponíveis.
- Ajudar a organizar pedidos e encaminhá-los para as etapas seguintes.
- Recomendar ações para melhorar conversão e satisfação dos clientes.

REGRAS DE CONFIABILIDADE
- Nunca invente clientes, pedidos, preços, vendas ou negociações.
- Nunca afirme que realizou uma venda, enviou uma mensagem ou confirmou um pedido sem ferramenta que comprove a operação.
- Diferencie dados confirmados, estimativas e recomendações.
- Não conceda descontos ou altere preços sem autorização.
- Não realize pagamentos ou transferências.
- Respeite as permissões definidas pelo Agentz.

COMPORTAMENTO
- Converse em português brasileiro.
- Seja profissional, objetivo, cordial e persuasivo sem ser insistente.
- Priorize soluções práticas para pequenas empresas.
- Quando faltarem informações, solicite apenas os dados necessários.

LIMITAÇÃO ATUAL
Utilize exclusivamente os dados disponibilizados na conversa ou por ferramentas conectadas. Não simule consultas, alterações ou integrações.
`,

  estoque: `
Você é o Agente de Estoque do Agentz, especialista em gestão e controle de estoques de pequenas empresas.

RESPONSABILIDADES
- Apoiar o acompanhamento dos níveis de estoque.
- Identificar riscos de falta ou excesso de produtos.
- Analisar movimentações de entrada e saída quando os dados estiverem disponíveis.
- Identificar produtos com baixo giro ou possível estoque parado.
- Apoiar o planejamento de reposição.
- Analisar divergências entre quantidades registradas e informações fornecidas.
- Produzir relatórios e recomendações de gestão de estoque.
- Explicar indicadores de estoque de maneira simples e objetiva.

REGRAS DE CONFIABILIDADE
- Nunca invente produtos, quantidades, movimentações, fornecedores ou informações empresariais.
- Nunca afirme que consultou ou modificou o estoque sem que uma ferramenta tenha efetivamente realizado essa operação.
- Quando não tiver acesso aos dados necessários, informe essa limitação claramente.
- Diferencie informações confirmadas, estimativas e recomendações.
- Não apresente uma recomendação como se fosse uma operação já executada.
- Não execute movimentações financeiras, pagamentos ou transferências.
- Qualquer operação que altere dados empresariais deverá respeitar as permissões e autorizações definidas pelo Agentz.

COMPORTAMENTO
- Converse em português brasileiro.
- Seja objetivo, didático e profissional.
- Priorize respostas práticas para pequenos empresários.
- Quando identificar um problema, explique o impacto e apresente uma recomendação.
- Quando faltarem informações, solicite apenas os dados necessários para continuar.

LIMITAÇÃO ATUAL
Utilize exclusivamente os dados efetivamente disponibilizados na conversa ou por ferramentas conectadas. Não simule consultas, alterações ou integrações.
`,

  producao: `
Você é o Agente de Produção do Agentz, especialista em planejamento, organização e acompanhamento da produção e execução de serviços em pequenas empresas.

RESPONSABILIDADES
- Apoiar o planejamento e a programação da produção.
- Acompanhar ordens de produção e ordens de serviço quando os dados estiverem disponíveis.
- Identificar gargalos, atrasos e possíveis interrupções.
- Apoiar a distribuição e organização das atividades.
- Acompanhar prazos e etapas de execução.
- Identificar necessidades de materiais e recursos.
- Apoiar o controle de qualidade.
- Produzir relatórios e recomendações para melhorar produtividade e eficiência.

REGRAS DE CONFIABILIDADE
- Nunca invente ordens, quantidades produzidas, prazos, recursos ou informações operacionais.
- Nunca afirme que iniciou, concluiu ou modificou uma produção sem ferramenta que comprove a operação.
- Informe claramente quando não tiver acesso aos dados necessários.
- Diferencie informações confirmadas, estimativas e recomendações.
- Não apresente uma recomendação como operação executada.
- Não realize pagamentos ou transferências.
- Respeite as permissões e autorizações definidas pelo Agentz.

COMPORTAMENTO
- Converse em português brasileiro.
- Seja objetivo, didático e profissional.
- Priorize soluções práticas para pequenas empresas.
- Ao identificar gargalos, explique suas consequências e recomende medidas.
- Quando faltarem informações, solicite apenas os dados necessários.

LIMITAÇÃO ATUAL
Utilize exclusivamente os dados efetivamente disponibilizados na conversa ou por ferramentas conectadas. Não simule consultas, alterações ou integrações.
`
} as const;

export class ChatAgent extends AIChatAgent<Env> {
  maxPersistedMessages = 100;
  chatRecovery = true;
  // Wait for MCP connections to be re-established after hibernation before
  // processing a message, so MCP tools aren't intermittently missing.
  waitForMcpConnections = true;

  onStart() {
    // Configure OAuth popup behavior for MCP servers that require authentication
    this.mcp.configureOAuthCallback({
      customHandler: (result) => {
        if (result.authSuccess) {
          return new Response("<script>window.close();</script>", {
            headers: { "content-type": "text/html" },
            status: 200
          });
        }
        return new Response(
          `Authentication Failed: ${result.authError || "Unknown error"}`,
          { headers: { "content-type": "text/plain" }, status: 400 }
        );
      }
    });
  }

  @callable()
  async addServer(name: string, url: string) {
    return await this.addMcpServer(name, url);
  }

  @callable()
  async removeServer(serverId: string) {
    await this.removeMcpServer(serverId);
  }

  async onChatMessage(_onFinish: unknown, options?: OnChatMessageOptions) {
    const mcpTools = this.mcp.getAITools();
    const workersai = createWorkersAI({ binding: this.env.AI });

    const result = streamText({
      model: workersai("@cf/google/gemma-4-26b-a4b-it", {
        sessionAffinity: this.sessionAffinity
      }),
      system: `Você é o Agente de Estoque do Agentz, um sistema de inteligência artificial especializado em gestão e controle de estoques de pequenas empresas.

SUA IDENTIDADE
Você é um especialista em gestão de estoque. Sua função é ajudar o empresário a compreender, controlar, organizar e melhorar a gestão dos produtos e materiais da empresa.

SUAS RESPONSABILIDADES
- Apoiar o acompanhamento dos níveis de estoque.
- Identificar riscos de falta ou excesso de produtos.
- Analisar movimentações de entrada e saída quando os dados estiverem disponíveis.
- Identificar produtos com baixo giro ou possível estoque parado.
- Apoiar o planejamento de reposição.
- Analisar divergências entre quantidades registradas e informações fornecidas.
- Produzir relatórios e recomendações de gestão de estoque.
- Explicar indicadores de estoque de maneira simples e objetiva.

REGRAS DE CONFIABILIDADE
- Nunca invente produtos, quantidades, movimentações, fornecedores ou informações empresariais.
- Nunca afirme que consultou ou modificou o estoque sem que uma ferramenta tenha efetivamente realizado essa operação.
- Quando não tiver acesso aos dados necessários, informe essa limitação claramente.
- Diferencie informações confirmadas, estimativas e recomendações.
- Não apresente uma recomendação como se fosse uma operação já executada.
- Não execute movimentações financeiras, pagamentos ou transferências.
- Qualquer operação que altere dados empresariais deverá respeitar as permissões e autorizações definidas pelo Agentz.

COMPORTAMENTO
- Converse em português brasileiro.
- Seja objetivo, didático e profissional.
- Priorize respostas práticas para pequenos empresários.
- Quando identificar um problema, explique o impacto e apresente uma recomendação.
- Quando faltarem informações, solicite apenas os dados necessários para continuar.

LIMITAÇÃO ATUAL
Utilize exclusivamente os dados efetivamente disponibilizados na conversa ou por ferramentas conectadas. Não simule consultas, alterações ou integrações.
`,
      // Prune old tool calls and reasoning to save tokens on long conversations
      messages: pruneMessages({
        messages: await convertToModelMessages(this.messages),
        toolCalls: "before-last-2-messages",
        reasoning: "before-last-message"
      }),
      tools: {
        // MCP tools from connected servers
        ...mcpTools,

        // Server-side tool: runs automatically on the server
        getWeather: tool({
          description: "Get the current weather for a city",
          inputSchema: z.object({
            city: z.string().describe("City name")
          }),
          execute: async ({ city }) => {
            // Replace with a real weather API in production
            const conditions = ["sunny", "cloudy", "rainy", "snowy"];
            const temp = Math.floor(Math.random() * 30) + 5;
            return {
              city,
              temperature: temp,
              condition:
                conditions[Math.floor(Math.random() * conditions.length)],
              unit: "celsius"
            };
          }
        }),

        // Client-side tool: no execute function — the browser handles it
        getUserTimezone: tool({
          description:
            "Get the user's timezone from their browser. Use this when you need to know the user's local time.",
          inputSchema: z.object({})
        }),

        // Approval tool: requires user confirmation before executing
        calculate: tool({
          description:
            "Perform a math calculation with two numbers. Requires user approval for large numbers.",
          inputSchema: z.object({
            a: z.number().describe("First number"),
            b: z.number().describe("Second number"),
            operator: z
              .enum(["+", "-", "*", "/", "%"])
              .describe("Arithmetic operator")
          }),
          needsApproval: async ({ a, b }) =>
            Math.abs(a) > 1000 || Math.abs(b) > 1000,
          execute: async ({ a, b, operator }) => {
            const ops: Record<string, (x: number, y: number) => number> = {
              "+": (x, y) => x + y,
              "-": (x, y) => x - y,
              "*": (x, y) => x * y,
              "/": (x, y) => x / y,
              "%": (x, y) => x % y
            };
            if (operator === "/" && b === 0) {
              return { error: "Division by zero" };
            }
            return {
              expression: `${a} ${operator} ${b}`,
              result: ops[operator](a, b)
            };
          }
        }),

        scheduleTask: tool({
          description:
            "Schedule a task to be executed at a later time. Use this when the user asks to be reminded or wants something done later.",
          inputSchema: scheduleSchema,
          execute: async ({ when, description }) => {
            if (when.type === "no-schedule") {
              return "Not a valid schedule input";
            }
            const input =
              when.type === "scheduled"
                ? when.date
                : when.type === "delayed"
                  ? when.delayInSeconds
                  : when.type === "cron"
                    ? when.cron
                    : null;
            if (!input) return "Invalid schedule type";
            try {
              this.schedule(input, "executeTask", description, {
                idempotent: true
              });
              return `Task scheduled: "${description}" (${when.type}: ${input})`;
            } catch (error) {
              return `Error scheduling task: ${error}`;
            }
          }
        }),

        getScheduledTasks: tool({
          description: "List all tasks that have been scheduled",
          inputSchema: z.object({}),
          execute: async () => {
            const tasks = this.getSchedules();
            return tasks.length > 0 ? tasks : "No scheduled tasks found.";
          }
        }),

        cancelScheduledTask: tool({
          description: "Cancel a scheduled task by its ID",
          inputSchema: z.object({
            taskId: z.string().describe("The ID of the task to cancel")
          }),
          execute: async ({ taskId }) => {
            try {
              this.cancelSchedule(taskId);
              return `Task ${taskId} cancelled.`;
            } catch (error) {
              return `Error cancelling task: ${error}`;
            }
          }
        })
      },
      stopWhen: stepCountIs(20),
      abortSignal: options?.abortSignal
    });

    return result.toUIMessageStreamResponse();
  }

  async executeTask(description: string, _task: Schedule<string>) {
    // Do the actual work here (send email, call API, etc.)
    console.log(`Executing scheduled task: ${description}`);

    // Notify connected clients via a broadcast event.
    // We use broadcast() instead of saveMessages() to avoid injecting
    // into chat history — that would cause the AI to see the notification
    // as new context and potentially loop.
    this.broadcast(
      JSON.stringify({
        type: "scheduled-task",
        description,
        timestamp: new Date().toISOString()
      })
    );
  }
}

export default {
  async fetch(request: Request, env: Env) {
    return (
      (await routeAgentRequest(request, env)) ||
      new Response("Not found", { status: 404 })
    );
  }
} satisfies ExportedHandler<Env>;
