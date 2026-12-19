import React, {type ReactNode} from 'react';
import Table from '@site/src/theme/MDXComponents/Table';
import styles from './results.module.css';

type Props = {
  columns: string[];
  rows: ReactNode[][];
};

export default function ResultTable({columns, rows}: Props) {
  return (
    <div className={styles.results}>
      <Table dense>
        <thead>
          <tr>{columns.map((column) => <th key={column} scope="col">{column}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {row.map((cell, position) => (
                <td key={columns[position]}>
                  <span aria-hidden="true">{columns[position]}</span>
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </Table>
    </div>
  );
}
