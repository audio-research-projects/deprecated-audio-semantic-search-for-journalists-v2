# Skills para trabajar con Vercel y Neon

Esta guía muestra cómo instalar skills de Neon y Vercel para agentes de código
compatibles. En este proyecto son especialmente útiles para consultas pgvector,
variables de entorno y tareas con Vercel CLI.

## Instalar desde la raíz del repositorio

Con Node.js y `npx` disponibles, ejecutar los comandos de las skills que se
quieran usar:

```bash
# Neon: SQL, esquema y pgvector
npx skills add https://github.com/neondatabase/agent-skills --skill neon-postgres

# Vercel: CLI oficial
npx skills add https://github.com/vercel/vercel --skill vercel-cli

# Vercel: despliegues y administración autenticada por token
npx skills add https://github.com/vercel-labs/agent-skills \
  --skill deploy-to-vercel \
  --skill vercel-cli-with-tokens
```

Cuando el CLI pregunte dónde instalarlas, elegir Codex y una instalación local
al proyecto. La ubicación recomendada es:

```text
.agents/skills/<nombre-de-la-skill>/SKILL.md
```

Instalarlas en la raíz permite que los agentes las encuentren al trabajar en
cualquier subdirectorio del repositorio. Si el asistente no las detecta
inmediatamente, reiniciar o recargar la sesión.

## Compartirlas con el equipo

Las skills son instrucciones para las herramientas de desarrollo, no parte del
runtime de la aplicación. Antes de agregarlas al repositorio, revisar su
contenido y confirmar que el equipo quiera mantenerlas. Si se adoptan,
versionar `.agents/skills/` y el `skills-lock.json` generado por el CLI, para
que el equipo comparta la selección y su origen. No hace falta instalar el
paquete entero si sólo se necesitan las skills indicadas arriba.

Las skills son contenido ejecutable en el contexto de un agente: revisar el
origen y las instrucciones antes de instalar actualizaciones.

## Skills instaladas dentro de `deploy/vercel/`

Una instalación hecha desde `deploy/vercel/` queda asociada a ese subproyecto y
puede no estar disponible cuando el agente se inicia desde la raíz. Usar esa
ubicación sólo si se quiere limitar las instrucciones al backend de Vercel y se
trabaja habitualmente desde ese directorio.

## Fuentes

- [CLI de Skills](https://www.skills.sh/docs/cli)
- [Skills de Neon](https://github.com/neondatabase/agent-skills)
- [Skills CLI de Vercel](https://github.com/vercel/vercel)
- [Skills adicionales de Vercel Labs](https://github.com/vercel-labs/agent-skills)
