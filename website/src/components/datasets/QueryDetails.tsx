import React, {type ReactNode} from 'react';
import {useDoc} from '@docusaurus/plugin-content-docs/client';
import Details from '@theme/Details';

export default function QueryDetails({title, children}: {title: string; children: ReactNode}) {
  const {metadata} = useDoc();
  if (!metadata.id.startsWith('guides/datasets/')) {
    return children;
  }
  return <Details summary={`SQL: ${title}`}>{children}</Details>;
}
