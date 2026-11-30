(() => {
  "use strict";

  const LIST_PATTERN = /^(\s*)([-+*]|\d{1,9}[.)])(?:[ \t]+)(.*)$/;
  const HEADING_PATTERN = /^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+[ \t]*)?$/;
  const HORIZONTAL_RULE_PATTERN = /^ {0,3}(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$/;

  function matchListItem(line) {
    const match = line.match(LIST_PATTERN);
    if (!match) return null;
    return {
      indent: match[1].replace(/\t/g, "    ").length,
      ordered: /^\d/.test(match[2]),
      start: /^\d/.test(match[2]) ? Number.parseInt(match[2], 10) : 1,
      content: match[3],
      contentIndent: match[0].length - match[3].length,
    };
  }

  function matchFence(line) {
    const match = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
    if (!match) return null;
    return { marker: match[1][0], length: match[1].length, info: match[2].trim() };
  }

  function isClosingFence(line, fence) {
    const match = line.match(/^ {0,3}(`{3,}|~{3,})\s*$/);
    return Boolean(match && match[1][0] === fence.marker && match[1].length >= fence.length);
  }

  function splitTableRow(line) {
    const cells = [];
    let current = "";
    let codeRun = 0;
    let escaped = false;

    for (let index = 0; index < line.length; index += 1) {
      const character = line[index];
      if (escaped) {
        current += `\\${character}`;
        escaped = false;
        continue;
      }
      if (character === "\\") {
        escaped = true;
        continue;
      }
      if (character === "`") {
        let length = 1;
        while (line[index + length] === "`") length += 1;
        const run = line.slice(index, index + length);
        if (!codeRun) codeRun = length;
        else if (codeRun === length) codeRun = 0;
        current += run;
        index += length - 1;
        continue;
      }
      if (character === "|" && !codeRun) {
        cells.push(current.trim());
        current = "";
      } else {
        current += character;
      }
    }
    if (escaped) current += "\\";
    cells.push(current.trim());
    if (cells[0] === "") cells.shift();
    if (cells.at(-1) === "") cells.pop();
    return cells;
  }

  function isTableDelimiter(line) {
    const cells = splitTableRow(line);
    return cells.length > 0 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
  }

  function isTableStart(lines, index) {
    if (index + 1 >= lines.length || !lines[index].includes("|")) return false;
    if (!isTableDelimiter(lines[index + 1])) return false;
    return splitTableRow(lines[index]).length === splitTableRow(lines[index + 1]).length;
  }

  function isBlockStart(lines, index) {
    const line = lines[index];
    return Boolean(
      matchFence(line)
      || HEADING_PATTERN.test(line)
      || HORIZONTAL_RULE_PATTERN.test(line)
      || /^ {0,3}>/.test(line)
      || matchListItem(line)
      || isTableStart(lines, index)
    );
  }

  function parseList(lines, startIndex) {
    const first = matchListItem(lines[startIndex]);
    const items = [];
    let current = null;
    let index = startIndex;

    while (index < lines.length) {
      const line = lines[index];
      if (!line.trim()) {
        if (!current) break;
        current.lines.push("");
        index += 1;
        continue;
      }

      const match = matchListItem(line);
      if (match && match.indent === first.indent && match.ordered === first.ordered) {
        const task = match.content.match(/^\[([ xX])\]\s+(.*)$/);
        current = {
          checked: task ? task[1].toLowerCase() === "x" : null,
          contentIndent: match.contentIndent,
          lines: [task ? task[2] : match.content],
        };
        items.push(current);
        index += 1;
        continue;
      }

      if (!current) break;
      const indentation = line.match(/^\s*/)[0].replace(/\t/g, "    ").length;
      if (indentation > first.indent) {
        current.lines.push(line.slice(Math.min(current.contentIndent, indentation)));
        index += 1;
        continue;
      }
      if (!match && !isBlockStart(lines, index)) {
        current.lines.push(line.trim());
        index += 1;
        continue;
      }
      break;
    }

    return {
      node: {
        type: "list",
        ordered: first.ordered,
        start: first.start,
        items: items.map((item) => ({
          checked: item.checked,
          children: parseLines(item.lines),
        })),
      },
      nextIndex: index,
    };
  }

  function parseTable(lines, startIndex) {
    const head = splitTableRow(lines[startIndex]);
    const align = splitTableRow(lines[startIndex + 1]).map((cell) => {
      if (cell.startsWith(":") && cell.endsWith(":")) return "center";
      if (cell.endsWith(":")) return "right";
      if (cell.startsWith(":")) return "left";
      return null;
    });
    const rows = [];
    let index = startIndex + 2;

    while (index < lines.length && lines[index].trim() && lines[index].includes("|")) {
      const cells = splitTableRow(lines[index]);
      rows.push(Array.from({ length: head.length }, (_, cellIndex) => cells[cellIndex] || ""));
      index += 1;
    }
    return { node: { type: "table", head, align, rows }, nextIndex: index };
  }

  function parseLines(lines) {
    const blocks = [];
    let index = 0;

    while (index < lines.length) {
      const line = lines[index];
      if (!line.trim()) {
        index += 1;
        continue;
      }

      const fence = matchFence(line);
      if (fence) {
        const content = [];
        index += 1;
        while (index < lines.length && !isClosingFence(lines[index], fence)) {
          content.push(lines[index]);
          index += 1;
        }
        if (index < lines.length) index += 1;
        blocks.push({
          type: "code",
          language: fence.info.split(/\s+/)[0].slice(0, 40),
          content: content.join("\n"),
        });
        continue;
      }

      const heading = line.match(HEADING_PATTERN);
      if (heading) {
        blocks.push({ type: "heading", level: heading[1].length, content: heading[2] });
        index += 1;
        continue;
      }

      if (HORIZONTAL_RULE_PATTERN.test(line)) {
        blocks.push({ type: "hr" });
        index += 1;
        continue;
      }

      if (/^ {0,3}>/.test(line)) {
        const quoted = [];
        while (index < lines.length) {
          const match = lines[index].match(/^ {0,3}>[ \t]?(.*)$/);
          if (!match) break;
          quoted.push(match[1]);
          index += 1;
        }
        blocks.push({ type: "quote", children: parseLines(quoted) });
        continue;
      }

      if (isTableStart(lines, index)) {
        const table = parseTable(lines, index);
        blocks.push(table.node);
        index = table.nextIndex;
        continue;
      }

      if (matchListItem(line)) {
        const list = parseList(lines, index);
        blocks.push(list.node);
        index = list.nextIndex;
        continue;
      }

      if (/^(?: {4}|\t)/.test(line)) {
        const content = [];
        while (index < lines.length && (/^(?: {4}|\t)/.test(lines[index]) || !lines[index].trim())) {
          content.push(lines[index].startsWith("\t") ? lines[index].slice(1) : lines[index].slice(4));
          index += 1;
        }
        blocks.push({ type: "code", language: "", content: content.join("\n").replace(/\n+$/, "") });
        continue;
      }

      const paragraph = [line];
      index += 1;
      while (index < lines.length && lines[index].trim() && !isBlockStart(lines, index)) {
        paragraph.push(lines[index]);
        index += 1;
      }
      blocks.push({ type: "paragraph", content: paragraph.join("\n") });
    }
    return blocks;
  }

  function parse(source) {
    return parseLines(String(source ?? "").replace(/\r\n?/g, "\n").split("\n"));
  }

  function findClosing(text, marker, fromIndex) {
    let index = text.indexOf(marker, fromIndex);
    while (index >= 0) {
      let slashCount = 0;
      for (let cursor = index - 1; cursor >= 0 && text[cursor] === "\\"; cursor -= 1) slashCount += 1;
      const previous = text[index - 1] || "";
      if (slashCount % 2 === 0 && previous && !/\s/.test(previous)) return index;
      index = text.indexOf(marker, index + marker.length);
    }
    return -1;
  }

  function isIntrawordUnderscore(text, index) {
    return /[\p{L}\p{N}]/u.test(text[index - 1] || "") && /[\p{L}\p{N}]/u.test(text[index + 1] || "");
  }

  function safeUrl(value) {
    const href = String(value || "").trim();
    const validation = href.replace(/[\u0000-\u0020\u007f]/g, "");
    if (/^(?:javascript|data|vbscript|file):/i.test(validation)) return "";
    if (/^https?:\/\//i.test(validation) || /^mailto:/i.test(validation)) return href;
    if (/^[a-z][a-z\d+.-]*:/i.test(validation)) return "";
    return href;
  }

  function parseLink(text, startIndex) {
    const match = text.slice(startIndex).match(/^(!?)\[([^\]]*)\]\(\s*(<[^>]*>|[^\s)]+)(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)/);
    if (!match) return null;
    const href = match[3].replace(/^<|>$/g, "");
    if (match[1]) {
      return {
        node: { type: "image", alt: match[2], href: safeUrl(href) },
        end: startIndex + match[0].length,
      };
    }
    return {
      node: { type: "link", href: safeUrl(href), children: parseInline(match[2]) },
      end: startIndex + match[0].length,
    };
  }

  function parseInline(text) {
    const nodes = [];
    let index = 0;

    const pushText = (value) => {
      if (!value) return;
      if (nodes.at(-1)?.type === "text") nodes.at(-1).text += value;
      else nodes.push({ type: "text", text: value });
    };
    const pushWrapped = (type, marker) => {
      const closing = findClosing(text, marker, index + marker.length);
      if (closing < 0 || !text[index + marker.length] || /\s/.test(text[index + marker.length])) return false;
      nodes.push({ type, children: parseInline(text.slice(index + marker.length, closing)) });
      index = closing + marker.length;
      return true;
    };

    while (index < text.length) {
      const character = text[index];
      if (character === "\\" && index + 1 < text.length && /[\\`*{}\[\]()#+\-.!_>~|]/.test(text[index + 1])) {
        pushText(text[index + 1]);
        index += 2;
        continue;
      }
      if (character === "\n") {
        nodes.push({ type: "br" });
        index += 1;
        continue;
      }
      if (character === "`") {
        const marker = text.slice(index).match(/^`+/)[0];
        const closing = text.indexOf(marker, index + marker.length);
        if (closing >= 0) {
          let content = text.slice(index + marker.length, closing).replace(/\n/g, " ");
          if (content.startsWith(" ") && content.endsWith(" ") && content.trim()) content = content.slice(1, -1);
          nodes.push({ type: "code", text: content });
          index = closing + marker.length;
          continue;
        }
      }
      if (character === "[" || (character === "!" && text[index + 1] === "[")) {
        const link = parseLink(text, index);
        if (link) {
          nodes.push(link.node);
          index = link.end;
          continue;
        }
      }
      if (character === "<") {
        const match = text.slice(index).match(/^<(https?:\/\/[^ >]+|mailto:[^ >]+)>/i);
        if (match) {
          nodes.push({ type: "link", href: safeUrl(match[1]), children: [{ type: "text", text: match[1] }] });
          index += match[0].length;
          continue;
        }
      }
      if (/^https?:\/\//i.test(text.slice(index)) && (!index || /[\s([{"'，。]/.test(text[index - 1]))) {
        let href = text.slice(index).match(/^https?:\/\/[^\s<]+/i)[0];
        href = href.replace(/[.,!?;:'"，。！？；：\]\}]+$/, "");
        while (href.endsWith(")") && (href.match(/\)/g) || []).length > (href.match(/\(/g) || []).length) href = href.slice(0, -1);
        nodes.push({ type: "link", href: safeUrl(href), children: [{ type: "text", text: href }] });
        index += href.length;
        continue;
      }

      const triple = text.slice(index, index + 3);
      if (["***", "___"].includes(triple)) {
        const closing = findClosing(text, triple, index + 3);
        if (closing > index + 3) {
          nodes.push({
            type: "strong",
            children: [{ type: "em", children: parseInline(text.slice(index + 3, closing)) }],
          });
          index = closing + 3;
          continue;
        }
      }

      const pair = text.slice(index, index + 2);
      if (pair === "**" || pair === "__") {
        if (!(pair === "__" && isIntrawordUnderscore(text, index)) && pushWrapped("strong", pair)) continue;
      }
      if (pair === "~~" && pushWrapped("del", pair)) continue;
      if (character === "*" || character === "_") {
        if (!(character === "_" && isIntrawordUnderscore(text, index)) && pushWrapped("em", character)) continue;
      }
      pushText(character);
      index += 1;
    }
    return nodes;
  }

  function appendInline(container, nodes, documentRef) {
    for (const node of nodes) {
      let element;
      switch (node.type) {
        case "text":
          container.append(documentRef.createTextNode(node.text));
          break;
        case "br":
          container.append(documentRef.createElement("br"));
          break;
        case "strong":
        case "em":
        case "del":
          element = documentRef.createElement(node.type);
          appendInline(element, node.children, documentRef);
          container.append(element);
          break;
        case "code":
          element = documentRef.createElement("code");
          element.className = "inline-code";
          element.textContent = node.text;
          container.append(element);
          break;
        case "link":
        case "image": {
          const label = node.type === "image" ? `图片：${node.alt || "未命名"}` : "";
          element = documentRef.createElement(node.href ? "a" : "span");
          if (node.href) {
            element.setAttribute("href", node.href);
            if (/^https?:\/\//i.test(node.href)) {
              element.setAttribute("target", "_blank");
              element.setAttribute("rel", "noopener noreferrer nofollow");
            }
          } else {
            element.className = "disabled-link";
            element.setAttribute("title", "该链接协议已禁用");
          }
          if (node.type === "image") element.textContent = label;
          else appendInline(element, node.children, documentRef);
          container.append(element);
          break;
        }
        default:
          break;
      }
    }
  }

  function renderCode(block, documentRef) {
    const wrapper = documentRef.createElement("div");
    wrapper.className = "code-block";
    const header = documentRef.createElement("div");
    header.className = "code-header";
    const language = documentRef.createElement("span");
    language.textContent = block.language || "代码";
    const copyButton = documentRef.createElement("button");
    copyButton.className = "code-copy";
    copyButton.type = "button";
    copyButton.setAttribute("data-copy-code", "");
    copyButton.setAttribute("aria-label", "复制代码");
    copyButton.textContent = "复制";
    header.append(language, copyButton);
    const pre = documentRef.createElement("pre");
    const code = documentRef.createElement("code");
    code.textContent = block.content;
    pre.append(code);
    wrapper.append(header, pre);
    return wrapper;
  }

  function renderBlocks(container, blocks, documentRef) {
    for (const block of blocks) {
      let element;
      switch (block.type) {
        case "paragraph":
          element = documentRef.createElement("p");
          appendInline(element, parseInline(block.content), documentRef);
          container.append(element);
          break;
        case "heading":
          element = documentRef.createElement(`h${block.level}`);
          appendInline(element, parseInline(block.content), documentRef);
          container.append(element);
          break;
        case "code":
          container.append(renderCode(block, documentRef));
          break;
        case "hr":
          container.append(documentRef.createElement("hr"));
          break;
        case "quote":
          element = documentRef.createElement("blockquote");
          renderBlocks(element, block.children, documentRef);
          container.append(element);
          break;
        case "list": {
          element = documentRef.createElement(block.ordered ? "ol" : "ul");
          if (block.ordered && block.start !== 1) element.setAttribute("start", String(block.start));
          for (const item of block.items) {
            const listItem = documentRef.createElement("li");
            if (item.checked != null) {
              listItem.className = "task-list-item";
              const checkbox = documentRef.createElement("input");
              checkbox.type = "checkbox";
              checkbox.disabled = true;
              checkbox.checked = item.checked;
              checkbox.setAttribute("aria-label", item.checked ? "已完成" : "未完成");
              listItem.append(checkbox);
            }
            renderBlocks(listItem, item.children, documentRef);
            element.append(listItem);
          }
          container.append(element);
          break;
        }
        case "table": {
          const wrapper = documentRef.createElement("div");
          wrapper.className = "table-wrapper";
          const table = documentRef.createElement("table");
          const thead = documentRef.createElement("thead");
          const headerRow = documentRef.createElement("tr");
          block.head.forEach((content, index) => {
            const cell = documentRef.createElement("th");
            if (block.align[index]) cell.style.textAlign = block.align[index];
            appendInline(cell, parseInline(content), documentRef);
            headerRow.append(cell);
          });
          thead.append(headerRow);
          const tbody = documentRef.createElement("tbody");
          for (const row of block.rows) {
            const rowElement = documentRef.createElement("tr");
            row.forEach((content, index) => {
              const cell = documentRef.createElement("td");
              if (block.align[index]) cell.style.textAlign = block.align[index];
              appendInline(cell, parseInline(content), documentRef);
              rowElement.append(cell);
            });
            tbody.append(rowElement);
          }
          table.append(thead, tbody);
          wrapper.append(table);
          container.append(wrapper);
          break;
        }
        default:
          break;
      }
    }
  }

  function render(container, source) {
    container.replaceChildren();
    container.classList.add("markdown-body");
    if (!source) return;
    renderBlocks(container, parse(source), document);
  }

  globalThis.MiniMarkdown = Object.freeze({ parse, render });
})();
